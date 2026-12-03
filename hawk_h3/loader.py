"""HawkH3ModelLoader -- the stock template's whole "Models" group in one node.

UNET -> MiniMax H3 sigma shift -> LoRA stack -> Sage attention -> Sol attention,
plus the text encoder and both VAEs. The reference workflow chains Sol before
Sage; we do the reverse, for the reason in ``apply_attention``. The Director takes the resulting pipe; the raw MODEL / CLIP / VAE
outputs are there for anything else in the graph.
"""

from __future__ import annotations

import os
import hashlib
import json
import logging

import folder_paths
import nodes
from comfy_api.latest import io, ui
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

from .common import CATEGORY, H3Pipe
from .lora_stack import apply_lora_stack, parse_lora_stack

logger = logging.getLogger("HawkH3")

NONE_FOUND = "(none found)"
ATTENTION_MODES = ["comfy default", "sage", "sol scheduled", "sol scheduled + sage", "vsa", "vsa + sage"]
#: VSA as FastH3 checkpoints are trained: 10% of video cubes kept, sparse from 20% of the schedule on.
VSA_KEEP = 0.10
VSA_START = 0.2


def is_fl2va(unet_name: str) -> bool:
    """A pure first/last-frame model: it reads no references. Hybrids (fl2va with ref2va's reference pathway put
    back) are named "hybrid" and read references like ref2va does."""
    stem = os.path.basename(unet_name or "").lower()
    return "fl2va" in stem and "hybrid" not in stem and "ref2va" not in stem
WEIGHT_DTYPES = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]


def _choices(folder: str, preferred: str, *hints: str) -> tuple[list[str], str]:
    """Dropdown options plus the best default: the template's file, else a name
    containing every hint, else the first file."""
    try:
        options = list(folder_paths.get_filename_list(folder))
    except Exception:
        options = []
    if not options:
        return [NONE_FOUND], NONE_FOUND
    if preferred in options:
        return options, preferred
    for option in options:
        if all(hint in option.lower() for hint in hints):
            return options, option
    return options, options[0]


def apply_attention(model, mode: str, tau_start: float, tau_end: float):
    """Optional attention backends. Each one degrades to a logged no-op when its
    package is missing, so a shared workflow still runs on a plainer machine.

    Sage is applied FIRST, which is not the order the reference workflow uses. Both
    backends write the same ``transformer_options["optimized_attention_override"]`` slot,
    and Sol reads whatever is already in it and calls that for every block it declines --
    masked attention, blocks outside its sigma window, anything under ``min_tokens``.
    Applying Sol first and Sage second silently overwrites Sol's routing while leaving its
    object patches in place: you pay Sol's overhead and get none of its speedup, and the
    summary still reports both as applied.
    """
    applied: list[str] = []

    # Sage first: VSA's declined (dense) calls run on whatever override is already installed.
    if mode.endswith("sage"):
        from comfy.ldm.modules import attention as comfy_attention

        if os.environ.get("HAWK_SAGE_BROKEN"):
            # Set by the Colab launcher when sageattention has no kernels for this GPU: calling it would
            # abort ComfyUI ("no kernel image is available"), not just this render.
            logger.warning("HawkH3: sageattention does not run on this GPU; continuing without it.")
        elif not getattr(comfy_attention, "SAGE_ATTENTION_IS_AVAILABLE", False):
            logger.warning("HawkH3: 'sage' needs the sageattention package; continuing without it.")
        else:
            sage = getattr(comfy_attention.attention_sage, "__wrapped__", comfy_attention.attention_sage)

            def attention_override_sage(func, *args, **kwargs):
                return sage(*args, **kwargs)

            model = model.clone()
            options = dict(model.model_options.get("transformer_options", {}))
            options["optimized_attention_override"] = attention_override_sage
            model.model_options["transformer_options"] = options
            applied.append("sage")

    if mode.startswith("sol"):
        # "SolAttnPatch" is kijai's Triton port; the older Saganaki22 pack called it
        # MiniMaxH3ScheduledSolAttentionPatch and is no longer published.
        patch_cls = (nodes.NODE_CLASS_MAPPINGS.get("SolAttnPatch")
                     or nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3ScheduledSolAttentionPatch"))
        if patch_cls is None:
            logger.warning(
                "HawkH3: 'sol' needs ComfyUI-SolAttn_triton "
                "(github.com/kijai/ComfyUI-SolAttn_triton) and Triton; continuing without it."
            )
        else:
            before = model
            try:
                if hasattr(patch_cls, "execute"):
                    # The port takes one threshold plus the sampling window it is active over. The old
                    # pack ramped tau from start to end; upstream has no equivalent any more, so
                    # tau_start is the threshold and tau_end is only reported.
                    # Positional, in the port's own schema order:
                    #   model, tau, start_percent, end_percent, min_tokens, int8_qk,
                    #   sink_conditioning, morton, morton_curve, dense_blocks, verbose
                    model = patch_cls.execute(
                        model, float(tau_start), 0.2, 0.9, 4096, True,
                        "exact_kv_and_rows", False, "2d_frame", "", False,
                    )[0]
                    applied.append(f"sol tau {tau_start:g}")
                else:
                    # enabled, tau_start, tau_end, curve, min_tokens, strict, dense_percent,
                    # thresh_type, int8_qk, int8_pv, sink_conditioning, dense_blocks
                    model = patch_cls().patch(
                        model, True, float(tau_start), float(tau_end), "linear", 4096, False,
                        0.0, "diag", False, False, "exact_kv", "",
                    )[0]
                    applied.append(f"sol tau {tau_start:g}->{tau_end:g}")
            except Exception as exc:
                logger.warning("HawkH3: Sol attention patch failed (%s); continuing without it.", exc)
                model = before

    if mode.startswith("vsa"):
        # FastH3-based checkpoints (10Eros-Max beta6/beta7/v1) were trained against VSA's sparse pattern: run dense
        # they show moving blotches. ComfyUI's own block-sparse node does it; its dense calls fall back to Sage.
        try:
            from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention

            model = apply_block_sparse_attention(
                model, tau=1.3, topk_ratio=VSA_KEEP, vsa=True, start_percent=VSA_START, end_percent=1.0,
                min_tokens=12288, dense_blocks=set(), sink_conditioning="exact_kv_and_rows", extra_tokens=0,
                verbose=False,
            )
            applied.append(f"vsa {VSA_KEEP:.0%}")
        except Exception as exc:  # an older ComfyUI, no comfy_kitchen, or no kernel for this GPU
            logger.warning("HawkH3: VSA sparse attention unavailable (%s); continuing without it.", exc)
        return model, applied

    # A backend that reports as applied but left no override in place is the failure that
    # started this: it looks fast in the summary and samples dense. Say so instead.
    if applied and "optimized_attention_override" not in model.model_options.get("transformer_options", {}):
        logger.warning(
            "HawkH3: %s reported as applied but no attention override is installed; "
            "sampling will fall back to ComfyUI's default attention.", " + ".join(applied)
        )

    return model, applied


class HawkH3ModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        unets, unet_default = _choices(
            "diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "minimax", "ref2va"
        )
        clips, clip_default = _choices(
            "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax_h3"
        )
        vaes, video_default = _choices("vae", "minimax_h3_video_vae_fp16.safetensors", "minimax", "video")
        _, audio_default = _choices("vae", "minimax_h3_audio_vae_fp32.safetensors", "minimax", "audio")

        return io.Schema(
            node_id="HawkH3ModelLoader",
            display_name="Hawk H3 Model Loader",
            category=CATEGORY,
            description=(
                "Loads the MiniMax H3 ref2va model, Qwen3-VL text encoder and both VAEs, "
                "then applies the sigma shift, a LoRA stack and optional Sol / Sage attention."
            ),
            search_aliases=["minimax", "h3", "loader", "hawk"],
            inputs=[
                io.Combo.Input("unet_name", options=unets, default=unet_default),
                io.Combo.Input("clip_name", options=clips, default=clip_default,
                               tooltip="Qwen3-VL 32B MiniMax H3 text encoder (loaded as CLIP type 'minimax')."),
                io.Combo.Input("video_vae", options=vaes, default=video_default),
                io.Combo.Input("audio_vae", options=vaes, default=audio_default),
                io.String.Input(
                    "lora_stack",
                    multiline=True,
                    default="",
                    placeholder=(
                        "one per line:  file.safetensors : strength [: v=1 a=1 t=1]\n"
                        "# lines starting with # are off. Plaguekind stack JSON also works."
                    ),
                    tooltip=(
                        "LoRAs applied in order. v/a/t scale only H3's video, audio and text "
                        "projection layers; the shared transformer blocks follow the main strength. "
                        "Prefer dropdowns? Leave this empty and add Hawk H3 LoRA Stack nodes after the loader."
                    ),
                ),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
                io.Combo.Input(
                    "attention",
                    options=ATTENTION_MODES,
                    default="sol scheduled + sage",
                    tooltip=(
                        "Sol needs ComfyUI-SolAttn_triton + Triton; Sage needs sageattention. A "
                        "missing backend is skipped with a log line, never an error."
                    ),
                ),
                io.Combo.Input("weight_dtype", options=WEIGHT_DTYPES, default="default", advanced=True),
                io.Combo.Input("clip_device", options=["default", "cpu"], default="default", advanced=True),
                io.Float.Input("sol_tau_start", default=1.25, min=0.0, max=4.0, step=0.05, advanced=True,
                               tooltip="Sol routing threshold. Higher is sparser and faster: about 1.0 keeps "
                                       "16% of blocks exact, 1.5 keeps 7%."),
                io.Float.Input("sol_tau_end", default=0.8, min=0.0, max=4.0, step=0.05, advanced=True,
                               tooltip="Kept so older workflows still load. The current Sol-Attn takes one "
                                       "threshold rather than ramping between two, so this is not applied."),
            ],
            outputs=[
                H3Pipe.Output("pipe", tooltip="Connect to Hawk H3 Director."),
                io.Model.Output("model"),
                io.Clip.Output("clip"),
                io.Vae.Output("vae"),
                io.Vae.Output("audio_vae"),
            ],
        )

    @classmethod
    def execute(
        cls,
        unet_name: str,
        clip_name: str,
        video_vae: str,
        audio_vae: str,
        lora_stack: str,
        shift_video: float,
        shift_audio: float,
        attention: str,
        weight_dtype: str = "default",
        clip_device: str = "default",
        sol_tau_start: float = 1.25,
        sol_tau_end: float = 0.8,
    ) -> io.NodeOutput:
        for label, value, folder in (
            ("unet_name", unet_name, "diffusion_models"),
            ("clip_name", clip_name, "text_encoders"),
            ("video_vae", video_vae, "vae"),
            ("audio_vae", audio_vae, "vae"),
        ):
            if value == NONE_FOUND:
                raise FileNotFoundError(
                    f"{label}: no files in models/{folder}. Download the MiniMax H3 weights from "
                    f"https://huggingface.co/Comfy-Org/MiniMax-H3 and restart ComfyUI."
                )

        entries = parse_lora_stack(lora_stack)  # fail on a typo before loading 60 GB

        model = nodes.UNETLoader().load_unet(unet_name, weight_dtype)[0]
        clip = nodes.CLIPLoader().load_clip(clip_name, type="minimax", device=clip_device)[0]
        vae = nodes.VAELoader().load_vae(video_vae)[0]
        avae = nodes.VAELoader().load_vae(audio_vae)[0]

        model = MiniMaxH3SigmaShift.execute(model, shift_video, shift_audio).args[0]
        model, clip = apply_lora_stack(model, clip, entries)
        model, applied = apply_attention(model, attention, sol_tau_start, sol_tau_end)

        # Identifies this exact model setup inside the Director's resume cache.
        signature = hashlib.sha256(
            json.dumps(
                [unet_name, weight_dtype, clip_name, video_vae, audio_vae, shift_video, shift_audio,
                 [vars(e) for e in entries], applied],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]

        pipe = {"model": model, "clip": clip, "vae": vae, "audio_vae": avae, "signature": signature,
                "unet_name": unet_name, "fl2va": is_fl2va(unet_name)}
        loras = ", ".join(f"{e.name}@{e.strength:g}" for e in entries) or "none"
        summary = (
            f"model: {unet_name}\nclip: {clip_name}\nshift: video {shift_video:g} / audio {shift_audio:g}\n"
            f"loras: {loras}\nattention: {', '.join(applied) or 'comfy default'}"
        )
        return io.NodeOutput(pipe, model, clip, vae, avae, ui=ui.PreviewText(summary))


__all__ = ["HawkH3ModelLoader"]

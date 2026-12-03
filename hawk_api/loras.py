"""Which LoRAs a render gets, checked against what is really in ComfyUI's models/loras.

Pure Python: the live file list is passed in (the service fetches it from ComfyUI's
``GET /models/loras``), so every rule here is unit-tested without a pod.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
from dataclasses import dataclass

EXAMPLE_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy", "loras.example.json")


class LoraError(ValueError):
    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


@dataclass
class LoraSpec:
    name: str
    strength: float = 1.0
    required: bool = False
    turbo: bool = False

    @classmethod
    def from_dict(cls, data, where: str) -> "LoraSpec":
        if isinstance(data, str):
            data = {"name": data}
        if not isinstance(data, dict) or not str(data.get("name", "")).strip():
            raise LoraError(f"{where}: every LoRA entry needs a name.")
        return cls(
            str(data["name"]).strip(),
            float(data.get("strength", 1.0)),
            bool(data.get("required", False)),
            bool(data.get("turbo", False)),
        )


@dataclass
class LoraConfig:
    defaults: list[LoraSpec]
    presets: dict[str, list[LoraSpec]]


@dataclass
class ResolvedLora:
    requested: str
    file: str
    strength: float
    turbo: bool
    source: str


def parse_config(data, where: str = "loras.json") -> LoraConfig:
    if not isinstance(data, dict):
        raise LoraError(f"{where} must be a JSON object with 'defaults' and 'presets'.")
    defaults = [LoraSpec.from_dict(item, f"{where} defaults") for item in data.get("defaults") or []]
    presets = {
        str(name): [LoraSpec.from_dict(item, f"{where} preset {name!r}") for item in items or []]
        for name, items in (data.get("presets") or {}).items()
    }
    return LoraConfig(defaults, presets)


def load_config(path: str) -> LoraConfig:
    """Read loras.json, creating it from deploy/loras.example.json on first use.
    Read on every request so edits apply without restarting the gateway. Defaults added to the shipped catalogue
    since the copy was made are merged in (_with_new_defaults), so new defaults reach pods that already have a
    loras.json without overwriting anything written there."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        shutil.copyfile(EXAMPLE_CONFIG, path)
    with open(path, "r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise LoraError(f"{path} is not valid JSON: {exc}") from None
    return parse_config(_with_new_defaults(data, path), path)


def save_defaults(path: str, entries: list[dict]) -> None:
    """Rewrite only the ``defaults`` list in loras.json, leaving presets and everything else alone.

    A default is switched off with ``strength: 0`` rather than by deleting it, because _with_new_defaults adds
    back any shipped name the file doesn't list -- a deleted one would reappear on the next read. Entries marked
    ``required`` in the shipped catalogue can't be dropped: the turbo LoRA decides the step count.
    """
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    current = {_stem(str(item.get("name") or "")): item for item in data.get("defaults") or [] if isinstance(item, dict)}
    required = {stem for stem, item in current.items() if item.get("required")}
    rows, seen = [], set()
    for entry in entries:
        name = str((entry or {}).get("name") or "").strip()
        if not name:
            raise LoraError("Give a LoRA file name.")
        stem = _stem(name)
        if stem in seen:
            raise LoraError(f"{name!r} is listed twice.")
        seen.add(stem)
        try:
            strength = float((entry or {}).get("strength", 1.0))
        except (TypeError, ValueError):
            raise LoraError(f"{name!r} needs a number for strength.") from None
        if not 0.0 <= strength <= 2.0:
            raise LoraError(f"{name!r}: strength should be between 0 and 2.")
        row = dict(current.get(stem) or {})
        row.update(name=name, strength=strength)
        rows.append(row)
    missing = [current[stem].get("name") for stem in required - seen]
    if missing:
        raise LoraError(f"{', '.join(str(m) for m in missing)} is required for renders and can't be removed.")
    data["defaults"] = rows
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(tmp, path)


def _with_new_defaults(data, path: str):
    """Defaults added to the shipped catalogue since this pod's copy was written still apply, the way the image
    catalogue picks up new LoRAs. Only names the copy doesn't list are added, so edits on the pod are kept; to
    switch a shipped default off, leave it in loras.json with strength 0 rather than deleting it."""
    if not isinstance(data, dict) or os.path.abspath(path) == os.path.abspath(EXAMPLE_CONFIG):
        return data
    try:
        with open(EXAMPLE_CONFIG, "r", encoding="utf-8") as handle:
            example = json.load(handle)
    except (OSError, ValueError):
        return data
    known = {_stem(str(item.get("name") or "")) for item in data.get("defaults") or [] if isinstance(item, dict)}
    fresh = [item for item in example.get("defaults") or []
             if isinstance(item, dict) and _stem(str(item.get("name") or "")) not in known]
    return {**data, "defaults": list(data.get("defaults") or []) + fresh} if fresh else data


def _normalise(path: str) -> str:
    return path.replace("\\", "/")


def _stem(path: str) -> str:
    base = _normalise(path).rsplit("/", 1)[-1]
    return re.sub(r"\.(safetensors|pt|pth|ckpt|bin)$", "", base, flags=re.IGNORECASE).lower()


def resolve_name(name: str, available: list[str], *, label: str = "LoRA", folder: str = "loras") -> str:
    """Match a requested file (a LoRA by default) to a real one, in order: exact path,
    file name (any folder, any case, extension optional), then a unique substring."""
    wanted = _normalise(name.strip())
    originals = {_normalise(f): f for f in available}
    if wanted in originals:
        return originals[wanted]

    by_name = sorted(f for n, f in originals.items() if _stem(n) == _stem(wanted))
    if len(by_name) == 1:
        return by_name[0]
    if len(by_name) > 1:
        raise LoraError(
            f"{label} {name!r} matches several files: {', '.join(by_name)}. Use the full path.",
            details={"requested": name, "matches": by_name},
        )

    needle = wanted.lower()
    contains = sorted(f for n, f in originals.items() if needle in n.lower())
    if len(contains) == 1:
        return contains[0]
    if len(contains) > 1:
        raise LoraError(
            f"{label} {name!r} matches several files: {', '.join(contains)}. Use a longer name or the full path.",
            details={"requested": name, "matches": contains},
        )

    stems = {_stem(n): f for n, f in originals.items()}
    close = [stems[s] for s in difflib.get_close_matches(_stem(wanted), list(stems), n=5, cutoff=0.4)]
    hint = f" Closest files: {', '.join(close)}." if close else " No similar files are in the folder."
    raise LoraError(
        f"{label} {name!r} is not in ComfyUI's models/{folder}.{hint}",
        details={"requested": name, "suggestions": close, "available_count": len(available)},
    )


def resolve_request(
    config: LoraConfig,
    available: list[str],
    *,
    loras: list[LoraSpec] = (),
    preset: str | None = None,
    use_defaults: bool = True,
) -> tuple[list[ResolvedLora], list[str]]:
    """Defaults, then the preset, then the request's own LoRAs. The same file listed
    twice keeps its first position and takes the later strength; strength 0 drops it
    (which is how a request switches off a default)."""
    warnings: list[str] = []
    chosen: dict[str, ResolvedLora] = {}

    def add(spec: LoraSpec, source: str) -> None:
        file = resolve_name(spec.name, available)
        turbo = spec.turbo or "turbo" in _stem(file)
        if file in chosen:
            entry = chosen[file]
            entry.strength, entry.source, entry.requested = spec.strength, source, spec.name
            entry.turbo = entry.turbo or turbo
        else:
            chosen[file] = ResolvedLora(spec.name, file, spec.strength, turbo, source)

    if use_defaults:
        for spec in config.defaults:
            if spec.strength == 0.0 and not spec.required:
                continue  # an option switched off: no lookup, so a pod without the file gets no warning for it
            try:
                add(spec, "default")
            except LoraError as exc:
                if spec.required:
                    raise LoraError(
                        f"Required default LoRA {spec.name!r} is missing on the pod, so the render was refused. "
                        f"{exc} Put the file in ComfyUI/models/loras, fix loras.json, or send use_default_loras=false.",
                        details={**exc.details, "required": True},
                    ) from None
                warnings.append(f"Default LoRA {spec.name!r} skipped: {exc}")

    if preset:
        if preset not in config.presets:
            names = ", ".join(sorted(config.presets)) or "none configured"
            raise LoraError(f"Unknown lora_preset {preset!r}. Presets: {names}.", details={"presets": sorted(config.presets)})
        for spec in config.presets[preset]:
            add(spec, f"preset:{preset}")

    for spec in loras:
        add(spec, "request")

    return [entry for entry in chosen.values() if entry.strength != 0.0], warnings


def default_status(config: LoraConfig, available: list[str]) -> list[dict]:
    rows = []
    for spec in config.defaults:
        row = {"name": spec.name, "strength": spec.strength, "required": spec.required, "turbo": spec.turbo}
        try:
            row.update(file=resolve_name(spec.name, available), present=True)
        except LoraError as exc:
            row.update(file=None, present=False, problem=str(exc))
        rows.append(row)
    return rows


def turbo_base(unet_name: str) -> bool:
    """A base model with a turbo distill baked in, such as 10Eros-Max's TURBO-hybrid builds -- and merges of one
    whose names drop the word: OliviaRossi's PRISM merges and the 10Eros-Max x Singularity mixes are 10Eros-Max's
    8-step turbo crossed with Singularity, and their author runs them at 8 steps with no turbo LoRA. Plain
    Singularity (a ref2va finetune) is not a turbo base and still takes the LoRA."""
    stem = _stem(unet_name or "")
    return "turbo" in stem or "prism" in stem or ("10eros" in stem and "singularity" in stem)


#: Video shift a base model was tuned for, when it is not the H3 default. Matched on the file name's stem.
#: 10Eros-Max beta6's author samples it at shift 10 video / 3 audio.
BASE_SHIFTS = (("10eros_max_h3_8stepturbo_beta6", 10.0),)


def base_shift(unet_name: str, current: float) -> tuple[float, str]:
    """(video shift, note) for this base model. The note is empty when the shift is left as it was."""
    stem = _stem(unet_name or "")
    for prefix, shift in BASE_SHIFTS:
        if stem.startswith(prefix) and shift != current:
            return shift, f"Video shift {shift:g} (not {current:g}): the value {os.path.basename(unet_name)} is tuned for."
    return current, ""


#: Sampler and schedule a base model was tuned for, when they are not the render defaults (res_multistep /
#: simple). Matched on words in the file name's stem. The PRISM merges' author samples them with Euler and the
#: Beta57 schedule; Beta57 comes from a custom-node pack the pod does not install, and ComfyUI's own "beta" is
#: the nearest built-in schedule. 10Eros-Max v1.0's author samples it with LCM / simple at 8-12 steps, and beta7
#: (FastH3 Omni based, video shift 12 like the stock model) the same: on res_multistep it comes out noisy and
#: over-bright (TenStrip/10Eros-Max discussions #71, #76, #106).
BASE_SAMPLERS = ((("prism",), "euler", "beta"), (("10eros", "singularity"), "euler", "beta"),
                 (("10eros", "_v1."), "lcm", "simple"), (("10eros", "beta7"), "lcm", "simple"))


def base_sampler(unet_name: str) -> tuple[str, str] | None:
    """(sampler, scheduler) this base model was tuned for, or None to keep the render's."""
    stem = _stem(unet_name or "")
    for words, sampler, scheduler in BASE_SAMPLERS:
        if all(word in stem for word in words):
            return sampler, scheduler
    return None


#: Attention a base model needs, when the server's default is wrong for it. 10Eros-Max beta6, beta7 and v1.0 are
#: built on FastH3, which is trained against VSA's sparse pattern: run dense they show moving blotches of noise
#: (TenStrip/10Eros-Max discussions #55, #76, #106).
BASE_ATTENTION = ((("10eros", "beta6"), "vsa + sage"), (("10eros", "beta7"), "vsa + sage"),
                  (("10eros", "_v1."), "vsa + sage"))


def base_attention(unet_name: str) -> str | None:
    """The attention backend this base model needs, or None to keep the server's."""
    stem = _stem(unet_name or "")
    for words, attention in BASE_ATTENTION:
        if all(word in stem for word in words):
            return attention
    return None


def fl2va_base(unet_name: str) -> bool:
    """A pure first/last-frame model (no reference pathway). Hybrids say "hybrid" and read references."""
    stem = _stem(unet_name or "")
    return "fl2va" in stem and "hybrid" not in stem and "ref2va" not in stem


def fl2va_turbo(resolved: list[ResolvedLora], available: list[str], unet_name: str) -> tuple[list[ResolvedLora], list[str]]:
    """On an FL2VA base, the ref2v turbo LoRA (the shipped default) is the wrong distill: swap in the fl2v one when
    it is installed (8-step first, it holds detail better than the 4-step 768p one), else drop it and sample at
    full steps."""
    if not fl2va_base(unet_name):
        return resolved, []
    wrong = [entry for entry in resolved if entry.turbo and "fl2v" not in _stem(entry.file)]
    if not wrong:
        return resolved, []
    kept = [entry for entry in resolved if entry not in wrong]
    if any(entry.turbo for entry in kept):
        return kept, [f"Turbo LoRA {wrong[0].file} left off: it is for ref2va, and an fl2v turbo is already applied."]
    fl2v = sorted((f for f in available if "fl2v" in _stem(f) and "turbo" in _stem(f)),
                  key=lambda f: ("8step" not in _stem(f), f))
    if not fl2v:
        return kept, [f"Turbo LoRA {wrong[0].file} left off: it is for ref2va, and no fl2v turbo LoRA is installed, "
                      f"so {os.path.basename(unet_name)} samples at full steps."]
    swapped = ResolvedLora(fl2v[0], fl2v[0], wrong[0].strength, True, wrong[0].source)
    return [swapped] + kept, [f"Turbo LoRA {fl2v[0]} instead of {wrong[0].file}: "
                              f"{os.path.basename(unet_name)} is a first/last-frame model."]


def mix_base(unet_name: str) -> bool:
    """A base with a LoRA mix merged in: 10Eros-Max carries Mystic, the anatomy and motion bundles and the sex
    concept LoRAs (its author, discussion #46), and the PRISM merges carry 10Eros-Max."""
    stem = _stem(unet_name or "")
    return "10eros" in stem or "prism" in stem


def drop_defaults_on_mix(resolved: list[ResolvedLora], unet_name: str) -> tuple[list[ResolvedLora], list[str]]:
    """Leave loras.json's defaults off a base that already has a LoRA mix inside it.

    The defaults (motion booster, NSFW all-in-one) are for the stock H3 base. Stacked on 10Eros-Max they add the
    same concepts twice: waxier skin, worse audio and faces that drift from the references, which is what users
    of every 10Eros beta report (TenStrip/10Eros-Max discussions #36, #40, #76, #99). A LoRA the request names
    itself, or a preset it picks, is kept -- only the ones added to every render are dropped.
    """
    if not mix_base(unet_name):
        return resolved, []
    dropped = [entry for entry in resolved if entry.source == "default" and not entry.turbo]
    if not dropped:
        return resolved, []
    note = (f"Default LoRAs {', '.join(e.file for e in dropped)} left off: {os.path.basename(unet_name)} has its own "
            "LoRA mix built in. Name one in the request to use it anyway.")
    return [entry for entry in resolved if entry not in dropped], [note]


def drop_baked_turbo(resolved: list[ResolvedLora], unet_name: str) -> tuple[list[ResolvedLora], list[str]]:
    """Leave turbo LoRAs off a base model that already has turbo inside it.

    Stacking the ref2v turbo LoRA on a TURBO checkpoint applies the same distill twice, which over-cooks the
    render rather than speeding it up, and the shipped loras.json attaches that LoRA to every render as a
    required default. So it is dropped here, whoever asked for it, and the render says so.
    """
    if not turbo_base(unet_name):
        return resolved, []
    dropped = [entry for entry in resolved if entry.turbo]
    notes = [f"Turbo LoRA {entry.file} left off: {os.path.basename(unet_name)} has turbo built in."
             for entry in dropped]
    return [entry for entry in resolved if not entry.turbo], notes


def choose_steps(resolved: list[ResolvedLora], requested: int | None, unet_name: str = "") -> tuple[int, str]:
    if requested:
        return int(requested), "set by the request"
    if turbo_base(unet_name):
        return 8, f"8 steps because {os.path.basename(unet_name)} has turbo built in"
    turbo = next((entry for entry in resolved if entry.turbo), None)
    if turbo:
        return 8, f"8 steps because turbo LoRA {turbo.file} is applied"
    return 30, "30 steps because no turbo LoRA is applied"


_APPLIED = re.compile(r"^(?P<name>.+?) @ (?P<strength>-?\d+(?:\.\d+)?(?:e-?\d+)?)")


def parse_applied(text: str) -> list[tuple[str, float]]:
    """Read Hawk H3 LoRA Stack's on-node summary ("file @ 0.8" lines)."""
    applied = []
    for line in (text or "").splitlines():
        match = _APPLIED.match(line.strip())
        if match:
            applied.append((match.group("name"), float(match.group("strength"))))
    return applied


def compare_applied(resolved: list[dict], applied: list[tuple[str, float]]) -> list[str]:
    expected = {entry["file"]: entry["strength"] for entry in resolved}
    actual = dict(applied)
    warnings = []
    for file, strength in expected.items():
        if file not in actual:
            warnings.append(f"LoRA {file} was requested but the LoRA Stack did not report applying it.")
        elif abs(actual[file] - strength) > 1e-3:
            warnings.append(f"LoRA {file} applied at {actual[file]:g} instead of {strength:g}.")
    for file in actual.keys() - expected.keys():
        warnings.append(f"LoRA {file} was applied but not requested.")
    return warnings

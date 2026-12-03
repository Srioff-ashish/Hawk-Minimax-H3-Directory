"""LoRA resolution rules. Pure Python: python -m unittest discover -s tests_api -p 'test_loras.py'"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api.loras import (  # noqa: E402
    LoraError,
    LoraSpec,
    choose_steps,
    compare_applied,
    default_status,
    parse_applied,
    parse_config,
    resolve_name,
    resolve_request,
)

AVAILABLE = [
    "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "styles/h3-realism-people-t2v-i2v-r2v.safetensors",
    "styles/Anime_Motion.safetensors",
    "chars/anime_motion.safetensors",
    "Minimax-h3_Singularity_64-fro95_lora.safetensors",
]

CONFIG = parse_config(
    {
        "defaults": [{"name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "required": True, "turbo": True}],
        "presets": {"realism": [{"name": "realism-people", "strength": 0.8}]},
    }
)


from hawk_api import loras


class ResolveName(unittest.TestCase):
    def test_exact_basename_substring(self):
        self.assertEqual(resolve_name(AVAILABLE[1], AVAILABLE), AVAILABLE[1])
        self.assertEqual(resolve_name("H3-Realism-People-T2V-I2V-R2V", AVAILABLE), AVAILABLE[1])
        self.assertEqual(resolve_name("singularity", AVAILABLE), AVAILABLE[4])
        self.assertEqual(resolve_name("styles\\h3-realism-people-t2v-i2v-r2v.safetensors", AVAILABLE), AVAILABLE[1])

    def test_ambiguous(self):
        with self.assertRaisesRegex(LoraError, "several files") as ctx:
            resolve_name("anime_motion", AVAILABLE)
        self.assertEqual(len(ctx.exception.details["matches"]), 2)

    def test_missing_suggests(self):
        with self.assertRaises(LoraError) as ctx:
            resolve_name("realism-peple", AVAILABLE)
        self.assertIn(AVAILABLE[1], ctx.exception.details["suggestions"])
        self.assertIn("LoRA 'realism-peple' is not in ComfyUI's models/loras", str(ctx.exception))

    def test_other_folders(self):
        models = ["minimax_h3_ref2va_pruned_int8_convrot.safetensors", "minimax_h3_ref2va_pruned_bf16.safetensors"]
        self.assertEqual(resolve_name("bf16", models, label="Base model", folder="diffusion_models"), models[1])
        with self.assertRaisesRegex(LoraError, "Base model 'fp8' is not in ComfyUI's models/diffusion_models"):
            resolve_name("fp8", models, label="Base model", folder="diffusion_models")


class ResolveRequest(unittest.TestCase):
    def test_defaults_preset_request_merge(self):
        resolved, warnings = resolve_request(
            CONFIG, AVAILABLE, preset="realism", loras=[LoraSpec("realism-people", 0.5), LoraSpec("singularity", 0.7)]
        )
        self.assertEqual([r.file for r in resolved], [AVAILABLE[0], AVAILABLE[1], AVAILABLE[4]])
        self.assertEqual(resolved[1].strength, 0.5)
        self.assertEqual(resolved[1].source, "request")
        self.assertTrue(resolved[0].turbo)
        self.assertEqual(warnings, [])

    def test_strength_zero_switches_off_a_default(self):
        resolved, _ = resolve_request(CONFIG, AVAILABLE, loras=[LoraSpec("turbo", 0.0)])
        self.assertEqual(resolved, [])

    def test_required_default_missing_refuses(self):
        with self.assertRaisesRegex(LoraError, "Required default LoRA"):
            resolve_request(CONFIG, AVAILABLE[1:])
        resolved, _ = resolve_request(CONFIG, AVAILABLE[1:], use_defaults=False)
        self.assertEqual(resolved, [])

    def test_optional_default_missing_warns(self):
        config = parse_config({"defaults": [{"name": "nope.safetensors"}]})
        resolved, warnings = resolve_request(config, AVAILABLE)
        self.assertEqual(resolved, [])
        self.assertEqual(len(warnings), 1)

    def test_unknown_preset(self):
        with self.assertRaisesRegex(LoraError, "Unknown lora_preset"):
            resolve_request(CONFIG, AVAILABLE, preset="cinema")

    def test_default_status(self):
        rows = default_status(CONFIG, AVAILABLE[1:])
        self.assertEqual((rows[0]["present"], rows[0]["required"]), (False, True))


class Steps(unittest.TestCase):
    def test_turbo_decides_default_steps(self):
        with_turbo, _ = resolve_request(CONFIG, AVAILABLE)
        self.assertEqual(choose_steps(with_turbo, None)[0], 8)
        without, _ = resolve_request(CONFIG, AVAILABLE, use_defaults=False, loras=[LoraSpec("singularity")])
        self.assertEqual(choose_steps(without, None)[0], 30)
        self.assertEqual(choose_steps(without, 12), (12, "set by the request"))
        # A request LoRA with "turbo" in its file name counts as turbo too.
        turbo_by_name, _ = resolve_request(parse_config({}), AVAILABLE, loras=[LoraSpec("turbo")])
        self.assertEqual(choose_steps(turbo_by_name, None)[0], 8)

    def test_a_base_with_a_lora_mix_runs_without_the_default_loras(self):
        config = parse_config({"defaults": [
            {"name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "required": True, "turbo": True},
            {"name": "Singularity_64", "strength": 0.8}],
            "presets": {"realism": [{"name": "realism-people", "strength": 0.8}]}})
        resolved, _ = resolve_request(config, AVAILABLE, preset="realism", loras=[LoraSpec("styles/Anime_Motion.safetensors", 0.5)])
        beta5 = "10Eros_Max_h3_TURBO-hybrid_beta5.safetensors"
        kept, notes = loras.drop_defaults_on_mix(resolved, beta5)
        self.assertEqual([e.file for e in kept],
                         ["minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                          "styles/h3-realism-people-t2v-i2v-r2v.safetensors", "styles/Anime_Motion.safetensors"],
                         "the default is dropped; the turbo LoRA is drop_baked_turbo's job; preset and request stay")
        self.assertIn("Minimax-h3_Singularity_64-fro95_lora.safetensors", notes[0])
        for base in ("10Eros_Max_h3_8stepTURBO_beta7.safetensors", "PRISM_DMAD_PDMD_int8.safetensors"):
            self.assertTrue(loras.mix_base(base), base)
        plain = "minimax_h3_ref2va_pruned_bf16.safetensors"
        self.assertEqual(loras.drop_defaults_on_mix(resolved, plain), (resolved, []), "the stock base keeps its defaults")
        self.assertFalse(loras.mix_base("Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"))

    def test_a_turbo_base_model_takes_turbo_steps_and_drops_the_turbo_lora(self):
        # 10Eros-Max's TURBO-hybrid has the ref/fl turbo distill baked in: the shipped turbo LoRA on top of it
        # applies the same thing twice, and without that LoRA the old rule fell back to 30 steps.
        eros = "10Eros_Max_h3_TURBO-hybrid_beta5_int8.safetensors"
        with_turbo, _ = resolve_request(CONFIG, AVAILABLE)
        kept, notes = loras.drop_baked_turbo(with_turbo, eros)
        self.assertFalse(any(entry.turbo for entry in kept), "no turbo LoRA on a turbo base")
        self.assertEqual(len(kept), len(with_turbo) - 1, "everything else stays")
        self.assertIn("has turbo built in", notes[0])
        steps, reason = choose_steps(kept, None, eros)
        self.assertEqual(steps, 8)
        self.assertIn(eros, reason)
        self.assertEqual(choose_steps(kept, 6, eros)[0], 6, "an explicit step count still wins")
        plain = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        self.assertEqual(loras.drop_baked_turbo(with_turbo, plain), (with_turbo, []), "an ordinary base is untouched")
        beta6 = "10Eros_Max_h3_8stepTURBO_beta6_int8.safetensors"
        self.assertTrue(loras.turbo_base(beta6))
        self.assertEqual(choose_steps(kept, None, beta6)[0], 8)
        self.assertEqual(loras.base_shift(beta6, 12.0)[0], 10.0)
        self.assertEqual(loras.base_shift(f"h3/{beta6}", 10.0), (10.0, ""), "already right: no note")
        self.assertEqual(loras.base_shift(eros, 12.0), (12.0, ""), "beta5 keeps the default shift")
        self.assertFalse(loras.turbo_base("10Eros_Max_h3_hybrid_beta5_int8.safetensors"),
                         "the non-turbo hybrid wants full steps and the turbo LoRA")
        for merge in ("PRISM_DMAD_PDMD_int8.safetensors", "10Eros_Max_SingularityV2_PRISM2_PikaFlex_0.85_int8HQ.safetensors",
                      "10Eros_Max_SingularityV2_PikaFlex_1.00_int8HQ.safetensors"):
            with self.subTest(merge=merge):
                self.assertTrue(loras.turbo_base(merge), "10Eros-Max's turbo is inside the merge")
                self.assertEqual(loras.base_sampler(merge), ("euler", "beta"))
        singularity = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
        self.assertFalse(loras.turbo_base(singularity), "plain Singularity is not turbo: it keeps the turbo LoRA")
        self.assertIsNone(loras.base_sampler(singularity))
        self.assertIsNone(loras.base_sampler(beta6), "the 10Eros bases keep the render's sampler")
        self.assertEqual(loras.base_sampler("10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors"), ("lcm", "simple"))
        self.assertTrue(loras.turbo_base("10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors"))
        beta7 = "10Eros_Max_h3_8stepTURBO_beta7.safetensors"
        self.assertEqual(loras.base_sampler(beta7), ("lcm", "simple"), "beta7 is tuned for LCM / simple")
        self.assertEqual(loras.base_shift(beta7, 12.0), (12.0, ""), "and keeps shift 12")
        self.assertEqual(choose_steps(kept, None, beta7)[0], 8)
        self.assertIsNone(loras.base_sampler("10Eros_Max_h3_TURBO-hybrid_beta5.safetensors"), "beta5 is left as it is")


class Applied(unittest.TestCase):
    def test_parse_and_compare(self):
        text = f"{AVAILABLE[0]} @ 1\n{AVAILABLE[1]} @ 0.8  (v=1 a=0 t=1)"
        applied = parse_applied(text)
        self.assertEqual(applied, [(AVAILABLE[0], 1.0), (AVAILABLE[1], 0.8)])
        self.assertEqual(parse_applied("no LoRAs selected"), [])
        resolved = [{"file": AVAILABLE[0], "strength": 1.0}, {"file": AVAILABLE[1], "strength": 0.8}]
        self.assertEqual(compare_applied(resolved, applied), [])
        self.assertEqual(len(compare_applied(resolved, applied[:1])), 1)


if __name__ == "__main__":
    unittest.main()

class ShippedCatalogue(unittest.TestCase):
    """The defaults that ship with the code, and how they reach a pod that already has a loras.json."""

    def setUp(self):
        import json
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix="hawk_loras_")
        self.path = os.path.join(self.tmp, "loras.json")
        self.json = json

    def test_video_defaults_are_the_turbo_lora_motion_booster_and_aio(self):
        from hawk_api.loras import load_config
        config = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "deploy", "loras.example.json"))
        names = [(spec.name, spec.strength, spec.required) for spec in config.defaults]
        self.assertEqual(names, [("minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", 1.0, True),
                                 ("H3_Motion_BoosterV2.safetensors", 1.0, False),
                                 ("HMNSFW_AIO_V25.safetensors", 0.8, False),
                                 ("MysticXXX_MMH3-V4-ref2va.safetensors", 0.0, False)],
                         "Mystic XXX is an option: listed, off until given a strength")
        self.assertTrue(all(not spec.name.lower().startswith("krea2") for spec in config.defaults),
                        "image LoRAs never belong in the video defaults")

    def test_new_shipped_defaults_reach_a_pod_that_already_has_a_copy(self):
        from hawk_api.loras import load_config
        with open(self.path, "w", encoding="utf-8") as handle:  # what a pod from before the new defaults has
            self.json.dump({"defaults": [{"name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                                          "required": True, "turbo": True}], "presets": {}}, handle)
        names = [spec.name for spec in load_config(self.path).defaults]
        self.assertEqual(names, ["minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                                 "H3_Motion_BoosterV2.safetensors", "HMNSFW_AIO_V25.safetensors",
                                 "MysticXXX_MMH3-V4-ref2va.safetensors"])
        with open(self.path, "r", encoding="utf-8") as handle:
            self.assertEqual(len(self.json.load(handle)["defaults"]), 1, "the pod's own file is never rewritten")

    def test_an_option_left_off_is_not_used_or_warned_about(self):
        from hawk_api.loras import LoraConfig, LoraSpec, resolve_request
        config = LoraConfig([LoraSpec("turbo.safetensors", 1.0, True), LoraSpec("MysticXXX_MMH3-V4-ref2va.safetensors", 0.0)], {})
        chosen, warnings = resolve_request(config, ["turbo.safetensors"])
        self.assertEqual(([c.file for c in chosen], warnings), (["turbo.safetensors"], []),
                         "off, and not on this pod: no LoRA and no warning")
        config.defaults[1] = LoraSpec("MysticXXX_MMH3-V4-ref2va.safetensors", 0.7)
        chosen, _ = resolve_request(config, ["turbo.safetensors", "h3/MysticXXX_MMH3-V4-ref2va.safetensors"])
        self.assertEqual([(c.file, c.strength) for c in chosen],
                         [("turbo.safetensors", 1.0), ("h3/MysticXXX_MMH3-V4-ref2va.safetensors", 0.7)], "switched on in Settings")

    def test_the_pods_own_settings_win(self):
        from hawk_api.loras import load_config
        mine = {"defaults": [{"name": "H3_Motion_BoosterV2.safetensors", "strength": 0},
                             {"name": "HMNSFW_AIO_V25.safetensors", "strength": 0.4}], "presets": {}}
        with open(self.path, "w", encoding="utf-8") as handle:
            self.json.dump(mine, handle)
        applied = {spec.name: spec.strength for spec in load_config(self.path).defaults}
        self.assertEqual(applied["H3_Motion_BoosterV2.safetensors"], 0.0, "strength 0 switches a shipped default off")
        self.assertEqual(applied["HMNSFW_AIO_V25.safetensors"], 0.4, "a strength set on the pod is kept")
        self.assertIn("minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", applied, "and the rest still arrive")

class SaveDefaults(unittest.TestCase):
    def setUp(self):
        import shutil, tempfile
        self.path = os.path.join(tempfile.mkdtemp(), "loras.json")
        shutil.copyfile(loras.EXAMPLE_CONFIG, self.path)

    def rows(self):
        return [(s.name, s.strength) for s in loras.load_config(self.path).defaults]

    def test_strength_zero_switches_one_off_and_it_stays_off(self):
        loras.save_defaults(self.path, [{"name": n, "strength": 0.0 if "AIO" in n else v} for n, v in self.rows()])
        off = dict(self.rows())
        self.assertEqual(off["HMNSFW_AIO_V25.safetensors"], 0.0)
        # deleting instead would let _with_new_defaults add it straight back on the next read
        self.assertIn("HMNSFW_AIO_V25.safetensors", off, "kept in the file, at zero")

    def test_presets_and_other_keys_survive(self):
        before = json.load(open(self.path))
        loras.save_defaults(self.path, [{"name": n, "strength": v} for n, v in self.rows()])
        after = json.load(open(self.path))
        self.assertEqual(after.get("presets"), before.get("presets"))
        self.assertEqual(after.get("version"), before.get("version"))

    def test_a_required_default_cannot_be_dropped(self):
        with self.assertRaises(loras.LoraError) as caught:
            loras.save_defaults(self.path, [{"name": "H3_Motion_BoosterV2.safetensors", "strength": 1.0}])
        self.assertIn("required", str(caught.exception))

    def test_duplicates_and_bad_strengths_are_refused(self):
        with self.assertRaises(loras.LoraError):
            loras.save_defaults(self.path, [{"name": "a.safetensors"}, {"name": "a.safetensors"}])
        with self.assertRaises(loras.LoraError):
            loras.save_defaults(self.path, [{"name": "a.safetensors", "strength": 5}])

    def test_it_writes_atomically(self):
        loras.save_defaults(self.path, [{"name": n, "strength": v} for n, v in self.rows()])
        self.assertFalse(os.path.exists(self.path + ".tmp"))


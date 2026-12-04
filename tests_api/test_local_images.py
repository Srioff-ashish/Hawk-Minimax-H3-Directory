"""The local engines' ComfyUI graphs, and the LoRAs attached before one is built.

Pure Python plus a stub service: python -m unittest discover -s tests_api -p 'test_local_images.py'
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api import image_engines as ie  # noqa: E402
from hawk_api import local_images as li  # noqa: E402

FILES = {"unet": "qwen_image_2.1_int8_convrot.safetensors",
         "clip": "qwen3vl_8b_bf16.safetensors",
         "vae": "qwen_image_2.1_vae_bf16.safetensors"}


def nodes_of(graph: dict, class_type: str) -> list[dict]:
    return [node for node in graph.values() if node["class_type"] == class_type]


class Qwen21Graph(unittest.TestCase):
    """Text to image."""

    def build(self, **over) -> dict:
        args = dict(width=1024, height=1536, n=2, seed=11, loras=[], steps=30, cfg=2.0,
                    sampler="euler", scheduler="simple", prefix="p", **FILES)
        return li.qwen21_graph("a lamp", **{**args, **over})

    def test_the_text_encoder_loads_as_qwen_image(self):
        # The one field that fails quietly: Klein's "flux2" or Z-Image's "lumina2" here would load and
        # produce nonsense rather than raise, so it is worth pinning.
        loader = nodes_of(self.build(), "CLIPLoader")[0]
        self.assertEqual(loader["inputs"]["type"], "qwen_image",
                         "Qwen Image 2.1 needs the qwen_image encoder type, not flux2 or lumina2")

    def test_the_sampler_reads_the_end_of_the_lora_chain(self):
        graph = self.build(loras=[("a.safetensors", 1.0), ("b.safetensors", 0.5)])
        chain = nodes_of(graph, "LoraLoaderModelOnly")
        self.assertEqual(len(chain), 2, "both LoRAs should be in the chain")
        sampler = nodes_of(graph, "KSampler")[0]
        self.assertEqual(sampler["inputs"]["model"], ["l1", 0],
                         "sampling must run through every LoRA, not off the bare UNET")

    def test_without_loras_the_sampler_reads_the_unet_directly(self):
        self.assertEqual(nodes_of(self.build(), "KSampler")[0]["inputs"]["model"], ["1", 0],
                         "with nothing to chain, the model comes straight off the loader")

    def test_the_cache_node_is_only_added_when_comfyui_has_it(self):
        self.assertEqual(nodes_of(self.build(cache=False), "QwenImage21Cache"), [],
                         "an older ComfyUI must still get a graph it can run")
        cached = self.build(cache=True, loras=[("a.safetensors", 1.0)])
        self.assertEqual(nodes_of(cached, "QwenImage21Cache")[0]["inputs"]["model"], ["1", 0])
        self.assertEqual(cached["l0"]["inputs"]["model"], ["c", 0],
                         "the LoRA chain should hang off the cache, not bypass it")

    def test_the_sampler_settings_are_the_ones_passed(self):
        sampler = nodes_of(self.build(steps=25, cfg=1.0, sampler="er_sde", scheduler="beta"), "KSampler")[0]
        self.assertEqual((sampler["inputs"]["steps"], sampler["inputs"]["cfg"]), (25, 1.0))
        self.assertEqual((sampler["inputs"]["sampler_name"], sampler["inputs"]["scheduler"]), ("er_sde", "beta"),
                         "a LoRA that only behaves on er_sde/beta has to be able to say so")

    def test_the_batch_and_size_reach_the_latent(self):
        latent = nodes_of(self.build(width=896, height=1600, n=3), "EmptyLatentImage")[0]
        self.assertEqual((latent["inputs"]["width"], latent["inputs"]["height"]), (896, 1600))
        self.assertEqual(latent["inputs"]["batch_size"], 3)


class Qwen21EditGraph(unittest.TestCase):
    """Edit, where every reference goes through one TextEncodeQwenImage21 node."""

    def build(self, images, **over) -> dict:
        args = dict(images=images, width=None, height=None, seed=5, loras=[], steps=30, cfg=2.0,
                    sampler="euler", scheduler="simple", prefix="p", **FILES)
        return li.qwen21_edit_graph("put her at the table", **{**args, **over})

    def test_every_reference_gets_a_loader_wired_to_its_own_slot(self):
        graph = self.build([f"ref{i}.png" for i in range(li.QWEN21_MAX_REFS)])
        self.assertEqual(len(nodes_of(graph, "LoadImage")), 16, "all sixteen references should be loaded")
        encode = nodes_of(graph, "TextEncodeQwenImage21")[0]["inputs"]
        for slot in range(1, 17):
            # namespaced by the Autogrow input's own id; a bare "image_1" reaches execute() as a
            # stray keyword instead of being gathered into the node's images argument
            self.assertEqual(encode[f"images.image_{slot}"], [f"i{slot}", 0],
                             f"images.image_{slot} should read the {slot}th reference loader")
            self.assertNotIn(f"image_{slot}", encode,
                             f"image_{slot} without the images. prefix matches no slot on the node")
        self.assertNotIn("images.image_17", encode, "the node has no seventeenth slot")

    def test_more_references_than_the_node_has_slots_is_refused(self):
        with self.assertRaises(li.LocalImageError) as caught:
            self.build([f"ref{i}.png" for i in range(17)])
        self.assertTrue(caught.exception.fatal, "asking for a 17th is a wrong request, not a reason to fall back")
        self.assertIn("16", str(caught.exception), "say what the limit actually is")

    def test_an_edit_with_no_reference_is_refused(self):
        with self.assertRaises(li.LocalImageError):
            self.build([])

    def test_with_no_size_the_latent_comes_from_the_references(self):
        graph = self.build(["a.png"])
        self.assertEqual(nodes_of(graph, "EmptyLatentImage"), [],
                         "the encode node already sized a latent, so nothing should override it")
        self.assertEqual(nodes_of(graph, "KSampler")[0]["inputs"]["latent_image"], ["4", 2],
                         "the sampler should take the encode node's third output")

    def test_an_asked_for_size_replaces_that_latent(self):
        graph = self.build(["a.png"], width=1024, height=1024)
        self.assertEqual(nodes_of(graph, "EmptyLatentImage")[0]["inputs"]["width"], 1024)
        self.assertEqual(nodes_of(graph, "KSampler")[0]["inputs"]["latent_image"], ["6", 0])

    def test_both_conditionings_come_from_the_one_encode_node(self):
        sampler = nodes_of(self.build(["a.png"]), "KSampler")[0]["inputs"]
        self.assertEqual((sampler["positive"], sampler["negative"]), (["4", 0], ["4", 1]),
                         "the node returns both, so no separate negative encode is built")

    def test_the_negative_prompt_rides_on_the_encode_node(self):
        encode = nodes_of(self.build(["a.png"], negative="blurry"), "TextEncodeQwenImage21")[0]["inputs"]
        self.assertEqual(encode["negative_prompt"], "blurry")
        self.assertEqual(encode["resolution"], li.QWEN21_EDIT_RESOLUTION)


PE_T2I = "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors"
PE_I2I = "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors"


class Qwen21PromptEnhancer(unittest.TestCase):
    """The enhancer step both Qwen 2.1 graphs gain when it is switched on, and lose when it is not."""

    def t2i(self, **over) -> dict:
        return Qwen21Graph.build(self, **over)

    def edit(self, images, **over) -> dict:
        return Qwen21EditGraph.build(self, images, **over)

    def test_switched_off_the_graphs_are_exactly_what_they_were(self):
        self.assertEqual(self.t2i(pe=None), self.t2i(), "no enhancer means no change at all")
        self.assertEqual(self.edit(["a.png"], pe=None), self.edit(["a.png"]))
        self.assertEqual(nodes_of(self.t2i(), li.PE_NODE), [])

    def test_the_encoder_reads_the_rewrite_not_the_prompt(self):
        graph = self.t2i(pe={"file": PE_T2I, "kind": "t2i"})
        self.assertEqual(nodes_of(graph, "CLIPTextEncode")[0]["inputs"]["text"], ["pe", 0])
        generate = graph["pe"]["inputs"]
        self.assertEqual(generate["prompt"], "a lamp", "the enhancer is handed the prompt as written")
        self.assertEqual(generate["system_prompt"], li.pe_system_prompt("t2i"))
        self.assertTrue(generate["thinking"], "the checkpoint was trained with a reasoning block")
        self.assertEqual(generate["sampling_mode"], "on")
        self.assertEqual(generate["sampling_mode.presence_penalty"], 1.5)
        self.assertNotIn("temperature", generate, "a bare sub-input matches no slot on a DynamicCombo")
        self.assertEqual(graph["pe_clip"]["inputs"], {"clip_name": PE_T2I, "type": "stable_diffusion", "device": "default"})
        self.assertEqual(graph["pe_show"]["inputs"]["source"], ["pe", 0], "the rewrite is kept for the result")

    def test_the_shipped_system_prompts_ask_for_plain_text(self):
        # The Hugging Face card's prompt answers in JSON; that would be encoded, braces and all.
        self.assertIn("No JSON", li.pe_system_prompt("t2i"))
        self.assertIn("edit instruction", li.pe_system_prompt("i2i"))

    def test_lora_triggers_are_joined_on_after_the_rewrite(self):
        graph = self.t2i(pe={"file": PE_T2I, "kind": "t2i", "suffix": "ohwx"})
        self.assertEqual(graph["pe_join"]["inputs"], {"string_a": ["pe", 0], "string_b": "ohwx", "delimiter": ", "})
        self.assertEqual(nodes_of(graph, "CLIPTextEncode")[0]["inputs"]["text"], ["pe_join", 0],
                         "a trigger the enhancer paraphrased away would switch its LoRA off")

    def test_the_edit_enhancer_sees_every_reference_and_keeps_one_seed(self):
        graph = self.edit(["a.png", "b.png"], seed=7, pe={"file": PE_I2I, "kind": "i2i"}, pe_seed=5)
        self.assertEqual(graph["pe_batch"]["inputs"], {"images.image0": ["i1", 0], "images.image1": ["i2", 0]},
                         "BatchImagesNode counts from image0")
        self.assertEqual(graph["pe"]["inputs"]["image"], ["pe_batch", 0])
        self.assertEqual(graph["pe"]["inputs"]["sampling_mode.seed"], 5,
                         "one enhancer seed across an edit's takes, so ComfyUI runs it once")
        self.assertEqual(graph["pe_clip"]["inputs"]["type"], "qwen_image")
        self.assertEqual(nodes_of(graph, "TextEncodeQwenImage21")[0]["inputs"]["prompt"], ["pe", 0])

    def test_the_file_patterns_do_not_cross(self):
        self.assertTrue(li.PE_FILES["t2i"].search(PE_T2I) and not li.PE_FILES["t2i"].search(PE_I2I))
        self.assertTrue(li.PE_FILES["i2i"].search(PE_I2I) and not li.PE_FILES["i2i"].search(PE_T2I))
        encoder = li.LOCAL_MODELS["qwen21"]["files"]["clip"][1]
        self.assertFalse(encoder.search(PE_T2I), "an enhancer must never be loaded as Qwen 2.1's text encoder")


class PromptEnhancerSwitch(unittest.IsolatedAsyncioTestCase):
    """Whether a Qwen 2.1 image gets the enhancer: only when switched on, and never at the cost of the image."""

    class Comfy:
        def __init__(self, nodes):
            self.nodes = nodes

        async def object_info(self, name):
            return {name: {}} if name in self.nodes else None

    def engine(self, encoders, nodes=(li.PE_NODE,)):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        service = StubService(self.dir, [])
        service.comfy = self.Comfy(set(nodes))

        async def available_models(folder, refresh=False):
            return list(encoders) if folder == "text_encoders" else []
        service.available_models = available_models
        return li.LocalImageEngine(service)

    async def test_off_by_default(self):
        warnings = []
        self.assertIsNone(await self.engine([PE_T2I])._pe("t2i", "a lamp", "a lamp", warnings))
        self.assertEqual(warnings, [])

    async def test_on_with_the_file_it_is_used_with_the_triggers_split_off(self):
        engine = self.engine(["qwen3vl_8b_bf16.safetensors", PE_T2I, PE_I2I])
        engine.service.image_engines.save(qwen21_pe=True)
        pe = await engine._pe("t2i", "a lamp", "a lamp, ohwx", [])
        self.assertEqual(pe, {"file": PE_T2I, "kind": "t2i", "suffix": "ohwx"})
        self.assertEqual((await engine._pe("i2i", "x", "x", []))["file"], PE_I2I)

    async def test_on_without_the_file_the_image_is_still_made_and_says_why(self):
        engine = self.engine([PE_T2I])
        engine.service.image_engines.save(qwen21_pe=True)
        warnings = []
        self.assertIsNone(await engine._pe("i2i", "x", "x", warnings))
        self.assertIn("pe_i2i", warnings[0])

    async def test_on_without_the_node_the_image_is_still_made_and_says_why(self):
        engine = self.engine([PE_T2I], nodes=())
        engine.service.image_engines.save(qwen21_pe=True)
        warnings = []
        self.assertIsNone(await engine._pe("t2i", "x", "x", warnings))
        self.assertIn("TextGenerate", warnings[0])


class TheLocalModelPatterns(unittest.TestCase):
    """One ComfyUI folder holds every engine's files, so each engine's pattern has to pick its own."""

    #: What a pod running all three engines has on disk, plus the video files that share these folders.
    LISTING = {
        "diffusion_models": ["krea2_turbo_nvfp4.safetensors", "qwen_image_2.1_int8_convrot.safetensors",
                             "z_image_turbo_nvfp4.safetensors",
                             "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                             "p-h3-image_int8_convrot.safetensors"],
        "text_encoders": ["p-h3-image_prompt_upsampler_bf16.safetensors",
                          "p-h3-image_text_encoder_int8_convrot.safetensors",
                          "qwen3vl_4b_fp8_scaled.safetensors", "qwen3vl_8b_bf16.safetensors",
                          "qwen_3_4b_fp4_mixed.safetensors", "umt5_xxl.safetensors",
                          "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
        "vae": ["qwen_image_vae.safetensors", "qwen_image_2.1_vae_bf16.safetensors",
                "z_image_ae.safetensors", "p-h3-image_vae_int8_convrot.safetensors",
                "minimax_h3_video_vae_fp16.safetensors", "minimax_h3_audio_vae_fp32.safetensors"],
    }
    EXPECTED = {
        "ph3": ("p-h3-image_int8_convrot.safetensors", "p-h3-image_text_encoder_int8_convrot.safetensors",
                "p-h3-image_vae_int8_convrot.safetensors"),
        "krea2": ("krea2_turbo_nvfp4.safetensors", "qwen3vl_4b_fp8_scaled.safetensors", "qwen_image_vae.safetensors"),
        "qwen21": ("qwen_image_2.1_int8_convrot.safetensors", "qwen3vl_8b_bf16.safetensors",
                   "qwen_image_2.1_vae_bf16.safetensors"),
        "zimage": ("z_image_turbo_nvfp4.safetensors", "qwen_3_4b_fp4_mixed.safetensors", "z_image_ae.safetensors"),
    }

    def test_each_engine_finds_its_own_three_files_with_nothing_configured(self):
        for engine, expected in self.EXPECTED.items():
            with self.subTest(engine=engine):
                spec = li.LOCAL_MODELS[engine]
                found = tuple(li.pick_model("", self.LISTING[folder], pattern)
                              for folder, pattern in (spec["files"][key] for key in ("unet", "clip", "vae")))
                self.assertEqual(found, expected,
                                 f"{engine} must pick its own files out of the shared folders")

    def test_every_wired_engine_has_a_model_entry_and_a_descriptor(self):
        for engine in li.WIRED_ENGINES:
            with self.subTest(engine=engine):
                self.assertIn(engine, li.LOCAL_MODELS, "a wired engine needs files to look for")
                self.assertTrue(ie.get(engine).local, "a wired engine must be a local one")


class StubSettings:
    krea_adult_default = True

    def __init__(self, data_dir):
        self.data_dir = data_dir


class StubService:
    """Only the parts resolve_loras reaches: a LoRA listing, the settings store and a data directory."""

    def __init__(self, data_dir, files):
        self.settings = StubSettings(data_dir)
        self.image_engines = ie.ImageEngineStore(data_dir)
        self._files = files

    async def available_models(self, folder, refresh=False):
        return list(self._files) if folder == "loras" else []


class BaseLoras(unittest.IsolatedAsyncioTestCase):
    """The always-on repair LoRA, which the adult defaults must not be able to displace."""

    FIX = "qwen-image-2.1-fix-1.0-comfy.safetensors"
    NSFW = "NSFW Qwen Lora.safetensors"

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        shutil.copyfile(li.EXAMPLE_LORAS, os.path.join(self.dir, "image_loras.json"))

    def engine(self, files):
        # the catalogue matches on the bare name, the graph is handed the path it was found at
        return li.LocalImageEngine(StubService(self.dir, [f"qwen21/{name}" for name in files]))

    async def resolve(self, files, requested=None, adult_default=True):
        chosen, used, warnings = await self.engine(files).resolve_loras(
            requested, adult_default=adult_default, family="qwen21")
        return [name.rsplit("/", 1)[-1] for name, _ in chosen], used, warnings

    async def test_files_nobody_catalogued_are_classified_by_name(self):
        # An adult LoRA dropped in the folder has to count as adult before anyone catalogues it: the
        # uploaded-photo rule and the per-image adult limit both go by kind.
        items = {i.file.rsplit("/", 1)[-1]: i for i in await self.engine(
            ["My NSFW v9.safetensors", "Toon2Real_v3.safetensors", "qwen21_watercolor.safetensors"]).catalogue("qwen21")}
        self.assertEqual(items["My NSFW v9.safetensors"].kind, "adult")
        self.assertEqual(items["Toon2Real_v3.safetensors"].kind, "style")
        self.assertEqual(items["qwen21_watercolor.safetensors"].kind, "other")
        catalogued = {i.file: i for i in await self.engine(["NSFW Latest Lora.safetensors"]).catalogue("qwen21")}
        self.assertEqual(catalogued["NSFW Latest Lora.safetensors"].kind, "adult")
        self.assertTrue(catalogued["NSFW Latest Lora.safetensors"].installed)

    async def test_it_attaches_with_nothing_asked_for(self):
        names, _, warnings = await self.resolve([self.FIX])
        self.assertEqual(names, [self.FIX], "the repair LoRA should be on every image of this family")
        self.assertEqual(warnings, [])

    async def test_it_survives_a_request_naming_its_own_adult_lora(self):
        # the case the old whole-list gate broke: naming an adult LoRA stood the defaults down entirely,
        # and the repair LoRA went with them
        names, _, _ = await self.resolve([self.FIX, self.NSFW], requested=[{"name": self.NSFW}])
        self.assertIn(self.FIX, names, "an adult LoRA in the request must not switch off the repair LoRA")
        self.assertIn(self.NSFW, names)

    async def test_it_is_not_applied_twice_when_the_request_names_it(self):
        names, _, _ = await self.resolve([self.FIX], requested=[{"name": self.FIX, "strength": 0.6}])
        self.assertEqual(names, [self.FIX], "naming it should set its strength, not stack a second copy")

    async def test_it_attaches_even_with_the_adult_defaults_switched_off(self):
        names, _, _ = await self.resolve([self.FIX, self.NSFW], adult_default=False)
        self.assertEqual(names, [self.FIX], "adult_default governs the adult pair, not the repair LoRA")

    async def test_it_does_not_count_as_one_of_the_engine_loras_the_user_chose(self):
        _, used, _ = await self.resolve([self.FIX, self.NSFW], requested=[{"name": self.NSFW}])
        automatic = {item.file.rsplit("/", 1)[-1] for item in used if item.automatic}
        self.assertEqual(automatic, {self.FIX}, "it arrived on its own, so its sampler hints must not take over")

    async def test_naming_only_the_repair_lora_keeps_the_adult_loras_sampler(self):
        # Naming the repair LoRA at 0.7 used to drop the NSFW LoRA's er_sde / cfg 1 for Qwen's own cfg 2,
        # which that LoRA cannot take: blurred images blotched magenta and green.
        _, used, _ = await self.resolve([self.FIX, self.NSFW], [{"name": self.FIX, "strength": 0.7}])
        hint = li.sampler_hint_for(used)
        self.assertEqual((hint.file.rsplit("/", 1)[-1], hint.sampler, hint.cfg), (self.NSFW, "er_sde", 1.0))

    async def test_a_named_lora_with_its_own_sampler_still_wins(self):
        _, used, _ = await self.resolve([self.FIX, self.NSFW], [{"name": self.NSFW, "strength": 0.6}])
        self.assertEqual(li.sampler_hint_for(used).sampler, "er_sde")

    def test_a_chosen_lora_without_hints_leaves_the_attached_adult_loras_sampler(self):
        # Every manhwa conversion names Anime2Real, the realism LoRA and the age slider, none with sampler settings,
        # while the automatic NSFW LoRA is still attached: it must keep its er_sde / beta / cfg 1, not run on euler.
        style = li.ImageLora(file="qwen21/qwen21_style.safetensors", kind="style", family="qwen21")
        nsfw = li.ImageLora(file=f"qwen21/{self.NSFW}", kind="adult", family="qwen21", sampler="er_sde", cfg=1.0,
                            automatic=True)
        self.assertIs(li.sampler_hint_for([style, nsfw]), nsfw)
        fix = li.ImageLora(file=f"qwen21/{self.FIX}", kind="other", family="qwen21")
        self.assertIs(li.sampler_hint_for([fix, nsfw]), nsfw, "the repair LoRA is not a choice")
        mine = li.ImageLora(file="qwen21/qwen21_mine.safetensors", kind="style", family="qwen21", sampler="euler")
        self.assertIs(li.sampler_hint_for([style, mine, nsfw]), mine, "a chosen LoRA's own settings still win")

    async def test_nsfw_v2_is_the_default_with_v1_as_the_fallback(self):
        v2 = "NSFW Latest Lora.safetensors"
        names, _, _ = await self.resolve([self.FIX, self.NSFW, v2])
        self.assertEqual(names, [self.FIX, v2])
        names, _, _ = await self.resolve([self.FIX, self.NSFW])
        self.assertEqual(names, [self.FIX, self.NSFW], "a pod with only v1 still gets an adult default")
        names, _, _ = await self.resolve([self.FIX, "NSFW Qwen by TheseAlpacas V2.safetensors", self.NSFW])
        self.assertEqual(names, [self.FIX, "NSFW Qwen by TheseAlpacas V2.safetensors"], "v2 under its published name")

    async def test_fix_v2_replaces_v1_when_installed(self):
        v2 = "qwen2.1-detail-fix-2.0.safetensors"
        names, _, warnings = await self.resolve([self.FIX, v2, self.NSFW])
        self.assertEqual((names, warnings), ([v2, self.NSFW], []))
        names, _, warnings = await self.resolve([v2, self.NSFW])
        self.assertEqual((names, warnings), ([v2, self.NSFW], []), "v2 alone is not 'missing the repair LoRA'")
        self.assertEqual(ie.ImageEngineStore.missing_base_loras({v2}), [])

    def test_the_catalogue_matches_civitai(self):
        items = {i.file: i for i in li.load_catalogue(li.EXAMPLE_LORAS)}
        self.assertEqual(items["lenovo_qwen21.safetensors"].trigger, "", "l3n0v0 is the Z-Image version's trigger")
        self.assertEqual(items["Anime2Real_LAtest.safetensors"].strength, 0.8)
        v2 = items["NSFW Latest Lora.safetensors"]
        self.assertEqual((v2.kind, v2.sampler, v2.scheduler, v2.steps), ("adult", "er_sde", "beta", 25))
        self.assertEqual((li.QWEN21_STEPS, li.QWEN21_CFG, li.QWEN21_SAMPLER, li.QWEN21_SCHEDULER),
                         (25, 1.0, "euler", "simple"), "ComfyUI's official Qwen Image 2.1 template")

    async def test_a_missing_one_warns_instead_of_vanishing(self):
        # a name that matches nothing attaches nothing and raises nothing, so this warning is the only
        # place a typo in an always-on LoRA can ever surface
        names, _, warnings = await self.resolve([self.NSFW])
        self.assertNotIn(self.FIX, names)
        self.assertEqual(len(warnings), 1, "a configured but missing always-on LoRA should say so")
        self.assertIn(self.FIX, warnings[0], "name the file, so the user can see which one to fix")

    async def test_it_warns_even_when_nothing_else_is_attached(self):
        _, _, warnings = await self.resolve([], adult_default=False)
        self.assertEqual(len(warnings), 1, "the early return for an empty request must not swallow it")

    async def test_a_shortened_name_does_not_stack_a_second_copy(self):
        # The duplicate guard compared exact stems while resolution accepted a substring, so a name the
        # agent shortened looked new to the guard, collected the automatic copy beside it, and then
        # resolved to that same file: one LoRA twice in the chain, at about double its allowed strength.
        names, _, _ = await self.resolve([self.FIX], requested=[{"name": "qwen-image-2.1-fix"}])
        self.assertEqual(names, [self.FIX],
                         "a shortened name means the same file, so it must not be attached again beside it")

    async def test_separators_do_not_decide_whether_a_lora_is_found(self):
        # The catalogue mixes all three -- "NSFW Qwen Lora.safetensors" beside "lenovo_qwen21" and
        # "qwen-image-2.1-fix-1.0-comfy" -- so an agent writing a name from memory picks whichever it saw.
        # Refusing the underscored spelling reports an installed LoRA as missing.
        for spelling in ("NSFW_Qwen_Lora", "nsfw-qwen-lora", "nsfw qwen lora"):
            with self.subTest(spelling=spelling):
                names, _, _ = await self.resolve([self.FIX, self.NSFW], requested=[{"name": spelling}])
                self.assertIn(self.NSFW, names, f"{spelling!r} names an installed LoRA and must reach it")

    async def test_a_name_missing_a_middle_word_still_reaches_one_file(self):
        # "nsfw lora" is neither the file nor a substring of it, but every word of it is in the name, and
        # exactly one installed LoRA answers to that. A name reaching several is still refused upstream.
        names, _, _ = await self.resolve([self.FIX, self.NSFW], requested=[{"name": "nsfw lora"}])
        self.assertIn(self.NSFW, names, "every word matched one installed file, so it should resolve")

    async def test_a_folder_qualified_name_resolves_to_its_file(self):
        # Results write LoRA names back with the family folder on the front, so the form the agent is most
        # likely to copy out of one job has to be usable in the next instead of matching nothing.
        names, _, _ = await self.resolve([self.FIX], requested=[{"name": f"qwen21/{self.FIX}", "strength": 0.9}])
        self.assertEqual(names, [self.FIX], "a folder-qualified name should resolve, and only once")


class StubComfy:
    """ComfyUI far enough for an edit to be set up. Submitting is an error: these tests are about what
    happens *before* anything renders."""

    def __init__(self, testcase):
        self.testcase = testcase

    async def queue_state(self):
        return [], []

    async def object_info(self, name):
        return {name: {}} if name == li.QWEN21_EDIT_NODE else None

    async def submit(self, graph, prompt_id):
        self.testcase.fail("a refused edit must never reach ComfyUI")


class EditService(StubService):
    def __init__(self, data_dir, loras, assets, testcase):
        super().__init__(data_dir, loras)
        self.comfy = StubComfy(testcase)
        self.store = self
        self._assets = assets
        self._models = {
            "diffusion_models": ["qwen_image_2.1_int8_convrot.safetensors"],
            "text_encoders": ["qwen3vl_8b_bf16.safetensors"],
            "vae": ["qwen_image_2.1_vae_bf16.safetensors"],
            "loras": [f"qwen21/{name}" for name in loras],
        }

    async def available_models(self, folder, refresh=False):
        return list(self._models.get(folder, []))

    def get_asset(self, asset_id):
        return self._assets.get(asset_id)

    lineage = get_asset


class EditGuardrails(unittest.IsolatedAsyncioTestCase):
    """check_edit on the Qwen 2.1 edit path. It moved from edit_klein to edit_qwen21 with the engine swap,
    and it is the rule that keeps adult LoRAs and sexual prompts off uploaded photos of possibly real people."""

    FIX = "qwen-image-2.1-fix-1.0-comfy.safetensors"
    NSFW = "NSFW Qwen Lora.safetensors"
    PHOTO = {"id": "up1", "filename": "her.jpg", "path": "her.jpg", "source": {"type": "upload"}}
    MADE = {"id": "gen1", "filename": "made.png", "path": "made.png",
            "source": {"type": "generated", "references": []}}

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        shutil.copyfile(li.EXAMPLE_LORAS, os.path.join(self.dir, "image_loras.json"))
        assets = {a["id"]: a for a in (self.PHOTO, self.MADE)}
        service = EditService(self.dir, [self.FIX, self.NSFW], assets, self)
        self.engine = li.LocalImageEngine(service)

    async def test_an_adult_lora_on_an_uploaded_photo_is_refused(self):
        with self.assertRaises(li.LocalImageError) as caught:
            await self.engine.edit_qwen21("put her on a balcony", [self.PHOTO], loras=[{"name": self.NSFW}])
        self.assertTrue(caught.exception.fatal, "a refusal must not fall through to another engine")
        self.assertIn("uploaded photos", str(caught.exception))

    async def test_a_sexual_edit_of_an_uploaded_photo_is_refused(self):
        with self.assertRaises(li.LocalImageError) as caught:
            await self.engine.edit_qwen21("remove her clothes", [self.PHOTO])
        self.assertTrue(caught.exception.fatal)
        self.assertIn("real people", str(caught.exception))

    async def test_an_image_made_from_an_uploaded_photo_is_still_a_photo(self):
        # the anti-laundering rule: generating from an upload and editing that does not clear it
        derived = {"id": "gen2", "filename": "d.png", "path": "d.png",
                   "source": {"type": "generated", "references": ["up1"]}}
        self.engine.service._assets["gen2"] = derived
        with self.assertRaises(li.LocalImageError):
            await self.engine.edit_qwen21("nude portrait", [derived])

    async def test_a_prompt_naming_a_minor_is_refused_before_anything_else(self):
        for prompt in ("a schoolgirl on a balcony", "make her look 15 years old", "a teen at the window"):
            with self.subTest(prompt=prompt), self.assertRaises(li.LocalImageError) as caught:
                await self.engine.edit_qwen21(prompt, [self.MADE])
            self.assertIn("under 18", str(caught.exception))

    def test_the_minor_check_reads_words_and_stated_ages_only(self):
        # Pinning the boundary rather than asserting a capability it does not have: _MINOR matches keywords
        # and an age written with its unit, so "15 years old" is caught and a bare "look 15" is not. It reads
        # the prompt and cannot see the output, so it is a filter on what is asked for, not a guarantee.
        li.check_prompt("a woman who looks 15")  # passes today
        with self.assertRaises(li.LocalImageError):
            li.check_prompt("a woman who looks 15 years old")

    async def test_the_adult_defaults_are_not_attached_to_an_uploaded_photo(self):
        chosen, used, _ = await self.engine.resolve_loras(
            None, adult_default=self.engine.adult_default and not li.from_upload(self.PHOTO), family="qwen21")
        self.assertNotIn(self.NSFW, [n.rsplit("/", 1)[-1] for n in dict(chosen)],
                         "an upload must not pick up the family's adult LoRA on its own")
        self.assertEqual([i.kind for i in used], ["detail"], "only the repair LoRA, which is not adult")


class WhichEngineCanLoadTheseLoras(unittest.IsolatedAsyncioTestCase):
    """Naming a LoRA names the engine, so the ladder has to be able to ask which engines qualify."""

    FILES = ["qwen21/NSFW Qwen Lora.safetensors", "qwen21/qwen-image-2.1-fix-1.0-comfy.safetensors",
             "krea2/snofs_krea2.safetensors", "krea2/krea2_mystic_xxx_v3.safetensors"]

    async def asyncSetUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        shutil.copyfile(li.EXAMPLE_LORAS, os.path.join(self.dir, "image_loras.json"))
        self.images = li.LocalImageEngine(StubService(self.dir, self.FILES))

    async def test_a_name_narrows_to_the_family_that_holds_it(self):
        self.assertEqual(await self.images.families_for_loras(["NSFW Qwen Lora"]), {"qwen21"})
        self.assertEqual(await self.images.families_for_loras(["snofs"]), {"krea2"})

    async def test_an_engine_with_nothing_installed_never_qualifies(self):
        # Z-Image has no catalogue on this pod. Without this the walk would hand it every LoRA request it
        # reached first, and every one of them would be refused outright.
        self.assertNotIn("zit", await self.images.families_for_loras(["snofs"]))

    async def test_names_from_two_families_leave_no_engine_able(self):
        # Nothing can load both, so the ladder is left alone and the request fails with its own reason.
        self.assertEqual(await self.images.families_for_loras(["snofs", "NSFW Qwen Lora"]), set())

    async def test_a_name_nothing_installed_matches_narrows_to_nothing(self):
        self.assertEqual(await self.images.families_for_loras(["no such lora"]), set())

    async def test_naming_none_leaves_every_family_in_play(self):
        self.assertEqual(await self.images.families_for_loras([]), set(ie.IMAGE_FAMILIES))
        self.assertEqual(await self.images.families_for_loras(["", "  ", None]), set(ie.IMAGE_FAMILIES))


class CorrectingWhereAFileCameFrom(unittest.IsolatedAsyncioTestCase):
    """Re-pointing a re-uploaded copy at the image it was copied from.

    A client that could not reach a generated image on disk downloaded it and uploaded it back. The copy
    arrived with no history, so the upload rules -- there because an uploaded photo may show a real person
    -- applied to a picture this pod drew from a prompt, and to everything later made from it.
    """

    def setUp(self):
        from hawk_api.jobs import HawkService

        self.assets = {
            "root": {"id": "root", "kind": "image", "source": {"type": "generated", "engine": "qwen21"}},
            "made": {"id": "made", "kind": "image",
                     "source": {"type": "generated", "engine": "krea2", "references": ["root"]}},
            "copy": {"id": "copy", "kind": "image", "filename": "lib_made_re.png", "source": {"type": "upload"}},
            "photo": {"id": "photo", "kind": "image", "source": {"type": "upload"}},
            "of_photo": {"id": "of_photo", "kind": "image",
                         "source": {"type": "generated", "engine": "krea2", "references": ["photo"]}},
        }
        service = type("Service", (), {
            "update_asset": HawkService.update_asset,
            "_correct_provenance": HawkService._correct_provenance,
            "_descends_from": HawkService._descends_from,
        })()
        service.store = type("Store", (), {
            "get_asset": staticmethod(lambda i: self.assets.get(i)),
            "lineage": staticmethod(lambda i: self.assets.get(i)),
            "add_asset": staticmethod(lambda a: self.assets.__setitem__(a["id"], a)),
        })()
        self.service = service

    def lookup(self, asset_id):
        return self.assets.get(asset_id)

    def test_a_corrected_copy_stops_counting_as_an_upload(self):
        self.assertTrue(li.from_upload(self.assets["copy"], self.lookup), "it arrives as an upload")
        self.service.update_asset("copy", generated_from="made")
        self.assertFalse(li.from_upload(self.assets["copy"], self.lookup),
                         "once it points at the image it was copied from, the chain is clean")

    def test_the_old_source_is_kept_and_the_change_can_be_undone(self):
        # The override of a content guardrail has to stay visible on the asset, not quietly rewrite history.
        self.service.update_asset("copy", generated_from="made")
        self.assertEqual(self.assets["copy"]["source"]["corrected_from"], {"type": "upload"})
        self.assertIn("corrected_at", self.assets["copy"]["source"])
        self.service.update_asset("copy", generated_from="")
        self.assertEqual(self.assets["copy"]["source"], {"type": "upload"}, "undone, exactly as it was")
        self.assertTrue(li.from_upload(self.assets["copy"], self.lookup))

    def test_an_origin_that_is_itself_an_upload_is_refused(self):
        from hawk_api.jobs import RequestError

        # Otherwise the correction launders what it exists to undo: naming an upload, or anything made from
        # one, as the origin only puts the photograph one more step away from the check.
        for origin in ("photo", "of_photo"):
            with self.subTest(origin=origin), self.assertRaises(RequestError):
                self.service.update_asset("copy", generated_from=origin)
        self.assertTrue(li.from_upload(self.assets["copy"], self.lookup), "and the copy is left alone")

    def test_an_origin_made_from_the_asset_itself_is_refused(self):
        from hawk_api.jobs import RequestError

        # Corrected first, so the chain through "later" is clean and the upload check has nothing to say:
        # what has to refuse this is the cycle guard, which is the only thing standing between a typo and
        # an asset that is its own ancestor.
        self.service.update_asset("copy", generated_from="made")
        self.assets["later"] = {"id": "later", "kind": "image",
                                "source": {"type": "generated", "references": ["copy"]}}
        self.assertFalse(li.from_upload(self.assets["later"], self.lookup))
        with self.assertRaises(RequestError) as caught:
            self.service.update_asset("copy", generated_from="later")
        self.assertIn("cannot also be its origin", str(caught.exception))
        self.assertEqual(self.assets["copy"]["source"]["references"], ["made"], "and the copy is untouched")

    def test_an_unknown_origin_and_an_asset_pointing_at_itself_are_refused(self):
        from hawk_api.jobs import RequestError

        for origin in ("nope", "copy"):
            with self.subTest(origin=origin), self.assertRaises(RequestError):
                self.service.update_asset("copy", generated_from=origin)

    def test_the_panel_can_say_which_ancestor_makes_it_a_photograph(self):
        # The refusal used to name neither the reason nor the file, so an image made here from a prompt
        # looked simply broken. This is what the viewer reads to say "an uploaded photo, through <id>".
        from hawk_api.jobs import HawkService

        self.service.provenance = HawkService.provenance.__get__(self.service)
        report = self.service.provenance("of_photo")
        self.assertTrue(report["from_upload"])
        self.assertEqual(report["upload_roots"], ["photo"], "name the ancestor the refusal is really about")
        self.assertEqual([row["id"] for row in report["chain"]], ["of_photo", "photo"])

        clean = self.service.provenance("made")
        self.assertFalse(clean["from_upload"])
        self.assertEqual(clean["upload_roots"], [])

        self.service.update_asset("copy", generated_from="made")
        fixed = self.service.provenance("copy")
        self.assertFalse(fixed["from_upload"])
        self.assertEqual(fixed["corrected_from"], {"type": "upload"}, "the override stays visible in the panel")

    def test_undoing_a_correction_that_was_never_made_is_refused(self):
        from hawk_api.jobs import RequestError

        with self.assertRaises(RequestError):
            self.service.update_asset("made", generated_from="")


class DeletingKeepsWhereImagesCameFrom(unittest.TestCase):
    """Deleting an image used to delete its history too. Images made from it still name it, and a reference
    with no record counts as an upload, so one delete put a whole chain of generated images under the upload
    rules for good."""

    def setUp(self):
        import tempfile

        from hawk_api.jobs import HawkService, Store
        from hawk_api.library import DriveBrowser

        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "jobs.sqlite3"))
        for asset in ({"id": "root", "kind": "image", "filename": "a.png", "path": "x", "created_at": 1.0,
                       "sha256": "aa", "source": {"type": "generated", "engine": "zimage"}},
                      {"id": "child", "kind": "image", "filename": "b.png", "path": "x", "created_at": 2.0,
                       "source": {"type": "generated", "engine": "qwen21", "references": ["root"]}}):
            self.store.add_asset(asset)
        drive = os.path.join(self.tmp.name, "drive")
        os.makedirs(os.path.join(drive, "Hawk H3", "Images", "2026-10-01"))
        exporter = type("Exporter", (), {"browser": DriveBrowser(drive),
                                         "settings": staticmethod(lambda: {"image_folder": "Hawk H3/Images"})})()
        self.drive = drive
        self.service = type("Service", (), {
            "provenance": HawkService.provenance, "restore_record": HawkService.restore_record,
            "store": self.store, "drive_exporter": exporter})()

    def tearDown(self):
        self.store._db.close()
        self.tmp.cleanup()

    def test_a_deleted_generated_image_keeps_its_children_generated(self):
        self.store.delete_asset("root")
        self.assertIsNone(self.store.get_asset("root"), "gone from the library")
        self.assertFalse(li.from_upload(self.store.get_asset("child"), self.store.lineage))
        report = self.service.provenance("child")
        self.assertFalse(report["from_upload"])
        self.assertTrue(report["chain"][1]["deleted"])

    def test_a_deleted_upload_still_counts_as_one(self):
        self.store.add_asset({"id": "photo", "kind": "image", "path": "x", "created_at": 3.0, "source": {"type": "upload"}})
        self.store.add_asset({"id": "edit", "kind": "image", "path": "x", "created_at": 4.0,
                              "source": {"type": "generated", "references": ["photo"]}})
        self.store.delete_asset("photo")
        self.assertTrue(li.from_upload(self.store.get_asset("edit"), self.store.lineage))

    def lose_root(self):
        # The old delete: no history kept.
        with self.store._lock:
            self.store._db.execute("DELETE FROM assets WHERE id = 'root'")
            self.store._db.commit()

    def test_a_lost_record_is_restored_from_the_drive_export(self):
        from hawk_api.jobs import RequestError

        self.lose_root()
        self.assertTrue(li.from_upload(self.store.get_asset("child"), self.store.lineage))
        with self.assertRaises(RequestError, msg="no Drive copy, no restore"):
            self.service.restore_record("root")
        with open(os.path.join(self.drive, "Hawk H3", "Images", "2026-10-01", "gen_a_photo_1_root.png"), "wb") as f:
            f.write(b"pixels")
        result = self.service.restore_record("root")
        self.assertEqual(result["referenced_by"], ["child"])
        self.assertFalse(li.from_upload(self.store.get_asset("child"), self.store.lineage))
        self.assertTrue(self.service.provenance("child")["chain"][1]["restored"], "the override stays visible")
        self.service.restore_record("root", undo=True)
        self.assertTrue(li.from_upload(self.store.get_asset("child"), self.store.lineage), "undone")

    def test_only_a_referenced_missing_image_can_be_restored(self):
        from hawk_api.jobs import RequestError

        with self.assertRaises(RequestError):
            self.service.restore_record("root")  # still in the library
        with self.assertRaises(RequestError):
            self.service.restore_record("nobody_made_anything_from_this")
        self.store.delete_asset("root")
        with self.assertRaises(RequestError):
            self.service.restore_record("root")  # deleted with its history: nothing lost


class MirroredConstants(unittest.TestCase):
    def test_the_base_loras_table_is_the_same_on_both_sides(self):
        # local_images mirrors image_engines because image_engines cannot import it back
        self.assertEqual(li.BASE_LORAS, ie.BASE_LORAS)

    def test_every_default_lora_belongs_to_the_family_that_lists_it(self):
        for table in (ie.BASE_LORAS, ie.DEFAULT_ADULT_LORAS):
            for family, entries in table.items():
                self.assertIn(family, ie.IMAGE_FAMILIES, f"{family} is not an image family")
                for entry in entries:
                    name = entry[0] if isinstance(entry, tuple) else entry
                    self.assertTrue(name.endswith(".safetensors"), name)

    def test_the_shipped_catalogue_covers_every_named_default(self):
        with open(li.EXAMPLE_LORAS, encoding="utf-8") as handle:
            catalogued = {e["file"] for e in json.load(handle)["loras"]}
        for table in (ie.BASE_LORAS, ie.DEFAULT_ADULT_LORAS):
            for family, entries in table.items():
                for entry in entries:
                    name = entry[0] if isinstance(entry, tuple) else entry
                    self.assertIn(name, catalogued,
                                  f"{family} attaches {name} on its own, so it must be in the catalogue "
                                  "with a kind and a strength")


try:
    from hawk_api.schemas import ImageRequest
except ImportError as exc:  # pragma: no cover
    ImageRequest = None
    _SCHEMA_WHY = str(exc)


@unittest.skipIf(ImageRequest is None, "schema test dependencies missing")
class TheRequestSchemaAndTheEngines(unittest.TestCase):
    """The request schema is checked before any engine is chosen, so a cap lower than an engine's
    own reach refuses references the engine would have accepted, and no engine code ever runs."""

    def test_the_reference_cap_reaches_the_widest_engine(self):
        widest = max(e.max_refs for e in ie.ENGINES.values())
        cap = next(m.max_length for m in ImageRequest.model_fields["reference_asset_ids"].metadata
                   if getattr(m, "max_length", None) is not None)
        self.assertGreaterEqual(cap, widest,
                                f"the schema stops at {cap} references but {widest} are usable, so the widest "
                                "engine can never be given a full set")

    def test_a_full_set_of_references_is_accepted(self):
        widest = max(e.max_refs for e in ie.ENGINES.values())
        request = ImageRequest(prompt="put her at the table", reference_asset_ids=[f"a{i}" for i in range(widest)])
        self.assertEqual(len(request.reference_asset_ids), widest,
                         "every reference the widest engine takes should survive validation")


class ThePromptKeptOnAnAsset(unittest.TestCase):
    """What the library shows for a picture, and the only thing that makes one reproducible by hand."""

    def test_a_full_length_qwen_prompt_survives_being_recorded(self):
        from hawk_api.jobs import PROMPT_RECORD_LIMIT

        # The agent is told to write Qwen a paragraph of four to five hundred words. At an average of
        # six characters a word with its spaces, that is the length the record has to hold.
        longest_asked_for = 500 * 6
        self.assertGreaterEqual(
            PROMPT_RECORD_LIMIT, longest_asked_for,
            f"prompts are written up to about {longest_asked_for} characters but only "
            f"{PROMPT_RECORD_LIMIT} are kept, so the library shows a sentence or two and the rest is lost")


class AReferenceWhoseFileIsGone(unittest.IsolatedAsyncioTestCase):
    """What happens to an edit when a restarted runtime kept the database and lost the pixels.

    The methods are exercised straight off HawkService rather than through a built service: all three
    reach only settings, the input folder and the Drive exporter, and standing those up is the whole
    point of the test.
    """

    def setUp(self):
        from hawk_api.jobs import HawkService

        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.input_dir = os.path.join(self.root, "comfy_input")
        self.drive = os.path.join(self.root, "drive")
        os.makedirs(self.input_dir)

        service = type("Service", (), {
            "ensure_asset_on_disk": HawkService.ensure_asset_on_disk,
            "local_asset_path": HawkService.local_asset_path,
            "drive_asset_path": HawkService.drive_asset_path,
            "_rebuild_lost_asset": HawkService._rebuild_lost_asset,
        })()
        service.settings = type("S", (), {"comfy_input_dir": self.input_dir})()
        browser = type("B", (), {"available": True, "root": self.drive})()
        service.drive_exporter = type("E", (), {
            "browser": browser, "settings": staticmethod(lambda: {"image_folder": "Images"}),
        })()
        self.service = service
        self.asset = {"id": "64d37a92a0e1", "kind": "image", "filename": "shot.png",
                      "path": "hawk_api/64d37a92a0e1/shot.png", "created_at": time.time()}

    def export(self, name="gen_a_shot_64d37a92.png"):
        """One exported copy, named the way export_assets names them: <slug>_<asset_id[:8]>.<ext>."""
        day = time.strftime("%Y-%m-%d", time.localtime(self.asset["created_at"]))
        folder = os.path.join(self.drive, "Images", day)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"exported pixels")

    def on_disk(self):
        return os.path.join(self.input_dir, self.asset["path"])

    async def test_the_export_is_copied_back_under_the_path_the_asset_records(self):
        # ComfyUI loads a reference by that stored path, so restoring it anywhere else would not help.
        self.export()
        self.assertTrue(await self.service.ensure_asset_on_disk(self.asset),
                        "an export exists, so the file should have been restored")
        self.assertEqual(open(self.on_disk(), "rb").read(), b"exported pixels",
                         "the reference should be readable at exactly the path the asset names")

    async def test_a_file_already_there_is_left_alone(self):
        os.makedirs(os.path.dirname(self.on_disk()))
        with open(self.on_disk(), "wb") as handle:
            handle.write(b"original pixels")
        self.export()
        self.assertTrue(await self.service.ensure_asset_on_disk(self.asset))
        self.assertEqual(open(self.on_disk(), "rb").read(), b"original pixels",
                         "the file on disk is the original; an export must never overwrite it")

    async def test_no_export_to_restore_from_is_reported_rather_than_guessed_at(self):
        # The honest answer when the database outlived the pixels: the edit cannot run, and the caller
        # says so by name instead of letting ComfyUI fail inside its loader.
        self.assertFalse(await self.service.ensure_asset_on_disk(self.asset),
                         "nothing was exported, so this must report the file as unrecoverable")
        self.assertFalse(os.path.exists(self.on_disk()))

    async def test_a_render_reference_is_restored_too_and_not_only_an_edit(self):
        # A video render loads its references through the same input folder and lost them the same way,
        # but reached the graph by a different route -- ComfyUI answered "Invalid image file", which says
        # nothing about why. _refs restores first and names the file when it cannot.
        from hawk_api.jobs import HawkService, RequestError

        self.service.store = type("Store", (), {"get_asset": staticmethod(lambda _id: self.asset)})()
        self.service._refs = HawkService._refs.__get__(self.service)
        self.service._lost_files_message = HawkService._lost_files_message
        reference = type("Ref", (), {"asset_id": self.asset["id"], "role": "picture",
                                     "label": "her", "for_video": True})()

        with self.assertRaises(RequestError) as caught:
            await self.service._refs([reference])
        self.assertIn("shot.png", str(caught.exception), "say which file, not just that something is wrong")
        self.assertIn("the pixels did not", str(caught.exception))

        self.export()
        refs = await self.service._refs([reference])
        self.assertEqual(open(self.on_disk(), "rb").read(), b"exported pixels",
                         "with an export to hand, the render should just work")
        self.assertEqual(refs[0].path, self.asset["path"], "and still load by the recorded path")

    async def test_a_record_restored_from_drive_finds_its_file_by_the_recorded_path(self):
        # A "Restored" record has a new id, and its file is the export named after the old one: only the path
        # the record keeps can find it, so without it the library shows a blank card.
        old = "534793c0"
        self.export(f"gen_rias_1_{old}.png")
        day = time.strftime("%Y-%m-%d", time.localtime(self.asset["created_at"]))
        self.asset["source"] = {"type": "drive", "path": f"Images/{day}/gen_rias_1_{old}.png"}
        self.assertTrue(await self.service.ensure_asset_on_disk(self.asset))
        self.assertEqual(open(self.on_disk(), "rb").read(), b"exported pixels")

        self.asset["source"] = {"type": "drive", "path": "../../etc/passwd"}
        self.assertIsNone(self.service.drive_asset_path(self.asset), "never a path outside Drive")

    async def test_a_retried_job_gets_its_references_back_before_it_is_resubmitted(self):
        # A render that failed when the runtime restarted keeps its graph, which loads the references from the
        # emptied input folder: the retry must restore them first, or ComfyUI answers "Invalid image file".
        from hawk_api.jobs import HawkService, RequestError

        job = {"id": "j1", "kind": "render", "status": "failed", "nodes": {}, "refs": [{"asset_id": self.asset["id"]}]}
        submitted = []

        async def submit(job):
            submitted.append(job["id"])
            return job

        self.service.store = type("Store", (), {"get_asset": staticmethod(lambda _id: self.asset)})()
        self.service.get_job = lambda _id: job
        self.service._submit = submit
        self.service._lost_files_message = HawkService._lost_files_message
        retry = HawkService.retry.__get__(self.service)

        with self.assertRaises(RequestError) as caught:
            await retry("j1")
        self.assertIn("shot.png", str(caught.exception), "a file that can't come back is named, not resubmitted")
        self.assertEqual(submitted, [])

        self.export()
        await retry("j1")
        self.assertEqual(open(self.on_disk(), "rb").read(), b"exported pixels")
        self.assertEqual(submitted, ["j1"])

    async def test_an_export_from_the_day_either_side_still_counts(self):
        # A restore can land either side of midnight from the export that made the file.
        self.asset["created_at"] = time.time() - 86400
        self.export()
        self.asset["created_at"] = time.time()
        self.assertTrue(await self.service.ensure_asset_on_disk(self.asset),
                        "the dated folder is a day out, which a restore near midnight makes ordinary")


if __name__ == "__main__":
    unittest.main()


PH3_FILES = {"unet": "p-h3-image_int8_convrot.safetensors",
             "clip": "p-h3-image_text_encoder_int8_convrot.safetensors",
             "vae": "p-h3-image_vae_int8_convrot.safetensors"}
PH3_UP = "p-h3-image_prompt_upsampler_bf16.safetensors"
PH3_LORA_FILE = "p-h3-image_lora_bf16.safetensors"


class PH3Sizes(unittest.TestCase):
    def test_no_size_is_pruna_8mp_portrait(self):
        self.assertEqual(li.ph3_size(None), (2368, 3552))

    def test_other_megapixels_keep_2_3_in_multiples_of_32(self):
        width, height = li.ph3_size(None, 4.0)
        self.assertEqual((width % 32, height % 32), (0, 0))
        self.assertAlmostEqual(width / height, 2 / 3, places=1)
        self.assertLess(abs(width * height - 4_000_000), 200_000)

    def test_every_recommended_size_passes_untouched(self):
        for name, (width, height) in li.PH3_SIZES.items():
            with self.subTest(name=name):
                self.assertEqual(li.ph3_size(f"{width}x{height}"), (width, height))

    def test_a_small_size_is_kept_not_capped_like_the_other_engines(self):
        self.assertEqual(li.ph3_size("1024x1536"), (1024, 1536))

    def test_above_8_5_mp_scales_down_keeping_the_aspect(self):
        width, height = li.ph3_size("4096x4096")
        self.assertLessEqual(width * height, li.PH3_MAX_PIXELS)
        self.assertEqual(width, height)

    def test_aspect_names_the_upsampler_knows(self):
        self.assertEqual(li.ph3_aspect(2368, 3552), "2:3")
        self.assertEqual(li.ph3_aspect(1920, 1080), "16:9")
        self.assertEqual(li.ph3_aspect(1000, 1010), "1:1")

    def test_a_bad_size_is_an_error(self):
        with self.assertRaises(li.LocalImageError):
            li.ph3_size("big")


class PH3Graph(unittest.TestCase):
    """Text to image, checked against Pruna's p-h3-image_text_to_image.json."""

    def graph(self, **kwargs):
        args = dict(width=2368, height=3552, seed=7, loras=[], prefix="t", **PH3_FILES)
        args.update(kwargs)
        return li.ph3_graph("a ramen shop", **args)

    def test_loaders_shift_and_sampling_match_the_workflow(self):
        graph = self.graph()
        self.assertEqual(nodes_of(graph, "CLIPLoader")[0]["inputs"]["type"], "minimax")
        shift = nodes_of(graph, "MiniMaxH3SigmaShift")[0]["inputs"]
        self.assertEqual((shift["shift_video"], shift["shift_audio"]), (1.0, 1.0), "not the video shifts of 12 / 3")
        self.assertEqual(nodes_of(graph, "ManualSigmas")[0]["inputs"]["sigmas"], li.PH3_SIGMAS)
        self.assertEqual(len(li.PH3_SIGMAS.split(",")), li.PH3_STEPS + 1)
        self.assertEqual(nodes_of(graph, "KSamplerSelect")[0]["inputs"]["sampler_name"], "euler")
        self.assertTrue(nodes_of(graph, "BasicGuider"), "no CFG guider, no negative prompt")
        self.assertFalse(nodes_of(graph, "KSampler"))
        cond = nodes_of(graph, li.PH3_NODE)[0]["inputs"]
        self.assertEqual((cond["width"], cond["height"], cond["prompt"]), (2368, 3552, "a ramen shop"))
        self.assertEqual(graph["7"]["inputs"]["latent_image"], ["4", 1], "the conditioning node supplies the latent")

    def test_without_the_upsampler_there_are_no_text_nodes(self):
        graph = self.graph()
        self.assertFalse(nodes_of(graph, "TextGenerate"))
        self.assertNotIn("pe_show", graph)

    def test_upsampler_gets_the_aspect_line_and_feeds_the_conditioning(self):
        graph = self.graph(width=3872, height=2176, upsampler={"file": PH3_UP, "mtp": False})
        up = nodes_of(graph, "TextGenerate")[0]["inputs"]
        self.assertEqual(up["prompt"], "Aspect ratio: 16:9\nRequest: a ramen shop")
        self.assertEqual((up["thinking"], up["use_default_template"], up["sampling_mode"]), (True, True, "off"))
        self.assertNotIn("mtp", up, "only sent to a TextGenerate that declares it")
        self.assertEqual(graph["up_clip"]["inputs"]["type"], "minimax")
        self.assertEqual(graph["4"]["inputs"]["prompt"], ["up", 0])
        self.assertIn("pe_show", graph, "the rewrite has to reach ComfyUI's history to be reported")

    def test_trigger_suffix_rides_after_the_rewrite(self):
        graph = self.graph(upsampler={"file": PH3_UP, "mtp": True, "suffix": "ohwx"})
        self.assertEqual(graph["up"]["inputs"]["mtp"], "auto")
        self.assertEqual(graph["4"]["inputs"]["prompt"], ["up_join", 0])

    def test_lora_mode_bypasses_pruna_lora_onto_the_h3_model_before_the_shift(self):
        graph = self.graph(unet="minimax_h3_fl2va_bf16.safetensors", base_lora=PH3_LORA_FILE,
                           loras=[("ph3/style.safetensors", 0.7)])
        self.assertEqual(graph["bl"]["class_type"], "LoraLoaderBypassModelOnly")
        self.assertEqual(graph["bl"]["inputs"]["model"], ["1", 0])
        self.assertEqual(graph["l0"]["inputs"]["model"], ["bl", 0])
        self.assertEqual(graph["shift"]["inputs"]["model"], ["l0", 0])
        self.assertEqual(graph["guide"]["inputs"]["model"], ["shift", 0])


class PH3EditGraph(unittest.TestCase):
    """Edits, checked against Pruna's p-h3-image_edit.json."""

    def graph(self, images, **kwargs):
        args = dict(width=None, height=None, seed=3, loras=[], prefix="t", **PH3_FILES)
        args.update(kwargs)
        return li.ph3_edit_graph("Put the hat from <Picture 2> on <Picture 1>.", images=images, **args)

    def test_first_image_is_scaled_to_4mp_and_the_rest_go_in_as_they_are(self):
        graph = self.graph(["a.png", "b.png", "c.png"])
        cond = graph["4"]["inputs"]
        self.assertEqual(cond["images.image_1"], ["s1", 0])
        self.assertEqual(graph["s1"]["inputs"]["megapixels"], 4.0)
        self.assertEqual((cond["images.image_2"], cond["images.image_3"]), (["i2", 0], ["i3", 0]))
        self.assertEqual((cond["width"], cond["height"]), (0, 0), "0 means the size of image_1")
        self.assertEqual(cond["vae"], ["3", 0])

    def test_a_size_overrides_image_1(self):
        cond = self.graph(["a.png"], width=2048, height=2048)["4"]["inputs"]
        self.assertEqual((cond["width"], cond["height"]), (2048, 2048))

    def test_limits(self):
        with self.assertRaises(li.LocalImageError):
            self.graph([])
        with self.assertRaises(li.LocalImageError) as caught:
            self.graph([f"{i}.png" for i in range(9)])
        self.assertTrue(caught.exception.fatal)

    def test_upsampler_sees_every_image_in_pruna_template(self):
        graph = self.graph(["a.png", "b.png", "c.png"], upsampler={"file": PH3_UP, "mtp": False})
        up = graph["up"]["inputs"]
        self.assertEqual(up["prompt"].count("<|vision_start|><|image_pad|><|vision_end|>"), 3)
        self.assertTrue(up["prompt"].startswith("<|im_start|>user\n<Picture 1>: "))
        self.assertIn("Edit <Picture 1>. Put the hat", up["prompt"])
        self.assertTrue(up["prompt"].endswith("<|im_start|>assistant\n<think>\n"))
        self.assertEqual((up["thinking"], up["use_default_template"], up["max_length"]), (False, False, 3072))
        self.assertEqual(graph["up_first"]["inputs"]["megapixels"], 1.0)
        batch = graph["up_batch"]["inputs"]
        self.assertEqual(batch, {"images.image0": ["up_first", 0], "images.image1": ["up_pad1", 0],
                                 "images.image2": ["up_pad2", 0]})
        self.assertEqual(graph["up_pad1"]["inputs"]["target_width"], ["up_size", 0])

    def test_qwen_style_tags_become_picture_tags(self):
        self.assertEqual(li.ph3_edit_prompt("Put <image2> into <image1>, like <Image_3>"),
                         "Put <Picture 2> into <Picture 1>, like <Picture 3>")


class PH3Service(StubService):
    def __init__(self, data_dir, models, nodes=(li.PH3_NODE, li.PE_NODE)):
        super().__init__(data_dir, models.get("loras", []))
        self.settings.ph3_unet, self.settings.ph3_clip, self.settings.ph3_vae = "", "", ""
        self._models = models
        nodes = set(nodes)

        class Comfy:
            async def object_info(self, name):
                return {"input": {"required": {}, "optional": {}}} if name in nodes else {}

            async def queue_state(self):
                return [], []
        self.comfy = Comfy()

    async def available_models(self, folder, refresh=False):
        return list(self._models.get(folder, []))


class PH3StatusAndLoras(unittest.IsolatedAsyncioTestCase):
    FULL = {"diffusion_models": [PH3_FILES["unet"]], "text_encoders": [PH3_FILES["clip"], PH3_UP],
            "vae": [PH3_FILES["vae"]], "loras": []}

    def engine(self, models, **kwargs):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        return li.LocalImageEngine(PH3Service(self.dir, models, **kwargs))

    async def test_installed_with_its_own_files(self):
        status = await self.engine(self.FULL).status("ph3")
        self.assertTrue(status["installed"], status["missing"])
        self.assertEqual(status["files"]["clip"], PH3_FILES["clip"], "never the upsampler as the text encoder")
        self.assertNotIn("lora", status["files"])

    async def test_runs_as_pruna_lora_on_a_stock_h3_when_its_model_is_absent(self):
        models = dict(self.FULL, diffusion_models=["minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                                                   "minimax_h3_fl2va_bf16.safetensors"],
                      loras=[PH3_LORA_FILE])
        status = await self.engine(models).status("ph3")
        self.assertTrue(status["installed"], status["missing"])
        self.assertEqual(status["files"]["unet"], "minimax_h3_fl2va_bf16.safetensors", "FL2VA, never ref2va")
        self.assertEqual(status["files"]["lora"], PH3_LORA_FILE)

    async def test_a_chosen_base_runs_pruna_lora_on_it_even_with_p_h3_installed(self):
        # Stock P-H3 was never trained on adult images; on 10Eros-Max FL2VA as a LoRA it renders them.
        eros = "10Eros_Max_H3_FL2VA-INT8-ConvRot.safetensors"
        models = dict(self.FULL, diffusion_models=[PH3_FILES["unet"], eros], loras=[PH3_LORA_FILE])
        engine = self.engine(models)
        engine.service.image_engines.save(ph3_base=eros)
        status = await engine.status("ph3")
        self.assertTrue(status["installed"], status["missing"])
        self.assertEqual((status["files"]["unet"], status["files"]["lora"]), (eros, PH3_LORA_FILE))
        engine.service.image_engines.save(ph3_base="")
        self.assertEqual((await engine.status("ph3"))["files"]["unet"], PH3_FILES["unet"], "back to Pruna's own")

    async def test_h3_video_loras_reach_p_h3_only_on_an_h3_base(self):
        # On 10Eros-Max FL2VA, P-H3 is the H3 transformer plus Pruna's LoRA, so the H3 NSFW all-in-one fits it.
        eros = "10Eros_Max_H3_FL2VA-INT8-ConvRot.safetensors"
        nsfw = "h3/HMNSFW_AIO_V25.safetensors"
        models = dict(self.FULL, diffusion_models=[PH3_FILES["unet"], eros], loras=[PH3_LORA_FILE, nsfw])
        engine = self.engine(models)
        engine.service.image_engines.save(ph3_base=eros)
        chosen, _, _ = await engine.resolve_loras([{"name": "HMNSFW_AIO_V25", "strength": 0.8}], family="ph3")
        self.assertEqual(chosen, [(nsfw, 0.8)])
        self.assertNotIn("HMNSFW_AIO_V25.safetensors", await engine.lora_basenames(), "still a video LoRA for renders")
        engine.service.image_engines.save(ph3_base="")
        with self.assertRaises(li.LocalImageError):  # Pruna's own reduced P-H3: an H3 LoRA does not fit it
            await engine.resolve_loras([{"name": "HMNSFW_AIO_V25"}], family="ph3")

    async def test_a_chosen_base_that_is_missing_says_what_to_download(self):
        models = dict(self.FULL, loras=[])
        engine = self.engine(models)
        engine.service.image_engines.save(ph3_base="10Eros_Max_H3_FL2VA-INT8-ConvRot.safetensors")
        status = await engine.status("ph3")
        self.assertFalse(status["installed"])
        self.assertTrue(any("10Eros_Max_H3_FL2VA" in m for m in status["missing"]), status["missing"])
        self.assertTrue(any("p-h3-image_lora" in m for m in status["missing"]), status["missing"])

    async def test_missing_model_names_both_ways_to_fix_it(self):
        status = await self.engine(dict(self.FULL, diffusion_models=[])).status("ph3")
        self.assertFalse(status["installed"])
        self.assertIn("p-h3-image_lora", status["missing"][0])

    async def test_an_old_comfyui_is_told_which_node(self):
        status = await self.engine(self.FULL, nodes=()).status("ph3")
        self.assertFalse(status["installed"])
        self.assertIn(li.PH3_NODE, status["missing"][0])

    async def test_pruna_lora_is_applied_by_the_engine_not_offered_as_a_choice(self):
        engine = self.engine(dict(self.FULL, loras=[PH3_LORA_FILE, "ph3_style.safetensors", "ph3/plain.safetensors"]))
        names = [item.file for item in await engine.catalogue("ph3")]
        self.assertNotIn(PH3_LORA_FILE, names)
        self.assertIn("ph3_style.safetensors", names)
        self.assertIn("ph3/plain.safetensors", names, "a file in models/loras/ph3 is classified by its folder")
        self.assertIn(PH3_LORA_FILE, await engine.lora_basenames(), "so video renders never offer it")

    async def test_upsampler_is_on_by_default_and_found(self):
        engine = self.engine(self.FULL)
        up = await engine._ph3_upsampler("a lamp", "a lamp, ohwx", [])
        self.assertEqual(up, {"file": PH3_UP, "mtp": False, "suffix": "ohwx"})

    async def test_upsampler_switched_off_or_missing_never_costs_the_image(self):
        engine = self.engine(dict(self.FULL, text_encoders=[PH3_FILES["clip"]]))
        warnings = []
        self.assertIsNone(await engine._ph3_upsampler("x", "x", warnings))
        self.assertIn("prompt_upsampler", warnings[0])
        engine.service.image_engines.save(ph3_upsampler=False)
        warnings = []
        self.assertIsNone(await engine._ph3_upsampler("x", "x", warnings))
        self.assertEqual(warnings, [])

    def test_ignored_settings_are_named(self):
        warnings = []
        li.LocalImageEngine._ph3_ignored(warnings, 30, "blurry", 3.0)
        self.assertIn("steps, negative, cfg were ignored", warnings[0])
        warnings = []
        li.LocalImageEngine._ph3_ignored(warnings, 8, "", None)
        self.assertEqual(warnings, [])

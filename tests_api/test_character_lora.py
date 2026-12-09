import importlib.util
import json
import pathlib
import tempfile
import unittest

_spec = importlib.util.spec_from_file_location(
    "character_lora", pathlib.Path(__file__).resolve().parent.parent / "tools" / "character_lora.py")
cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl)


def prov(asset_id, chain, roots=()):
    return {"id": asset_id, "upload_roots": list(roots), "chain": chain}


GEN = {"id": "aaa", "type": "generated"}


class GateTests(unittest.TestCase):

    def test_text_made_character_passes(self):
        assert cl.gate_problems([prov("aaa", [GEN, {"id": "bbb", "type": "generated"}])]) == []

    def test_upload_checked_unidentifiable_passes(self):
        assert cl.gate_problems([prov("up1", [{"id": "up1", "type": "upload", "identifiable": False}])]) == []

    def test_identifiable_upload_ancestor_is_refused(self):
        out = cl.gate_problems([prov("aaa", [GEN, {"id": "379765f48bb7", "type": "upload", "identifiable": True}],
                                     roots=["379765f48bb7"])])
        assert out and "379765f48bb7" in out[0]

    def test_denylisted_reproduction_is_refused_though_its_lineage_is_clean(self):
        out = cl.gate_problems([prov("4dfc3e601fdb", [{"id": "4dfc3e601fdb", "type": "generated"}])])
        assert out and "real person" in out[0]

    def test_missing_ancestor_is_refused(self):
        assert cl.gate_problems([prov("aaa", [GEN, {"id": "zzz", "type": "missing"}])])


class CaptionTests(unittest.TestCase):

    def test_captions_never_describe_identity_and_carry_the_trigger(self):
        for i in range(60):
            text = cl.caption("ab0l1", i)
            assert text.startswith("ab0l1 woman, ")
            for word in cl.IDENTITY_WORDS:
                assert word not in text.lower(), (i, word, text)

    def test_the_set_varies_and_includes_some_nude(self):
        shots = [cl.shot(i) for i in range(40)]
        assert len({s["caption"] for s in shots}) == 40
        assert 6 <= sum("nude" in s["caption"] for s in shots) <= 14
        assert {s["size"] for s in shots} == set(cl.SIZES.values())


class ConfigTests(unittest.TestCase):

    def test_steps_follow_the_images_left_after_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            shots = {}
            for i in range(30):
                (out / f"{i:03d}_x.png").write_bytes(b"x")
                shots[str(i)] = {"asset_id": f"id{i}", "file": f"{i:03d}_x.png", "caption": ""}
            (out / "028_x.png").unlink()
            (out / "029_x.png").unlink()
            (out / "manifest.json").write_text(json.dumps({"character": "Aboli", "trigger": "ab0l1", "shots": shots}))
            assert cl.main(["config", tmp, "--model", "m", "--arch", "a"]) == 0
            text = (out / "aboli_v1.yaml").read_text()
            assert "steps: 2520" in text and 'trigger_word: "ab0l1"' in text and 'arch: "a"' in text


class PublishTests(unittest.TestCase):

    def test_publish_keeps_the_lora_and_its_entry_on_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, drive, comfy = (pathlib.Path(tmp, d) for d in ("data", "drive", "comfy"))
            out.mkdir(); drive.mkdir(); (comfy / "models" / "loras").mkdir(parents=True)
            (out / "manifest.json").write_text(json.dumps({"character": "Aboli", "trigger": "ab0l1", "shots": {}}))
            ckpt = pathlib.Path(tmp, "step_2000.safetensors")
            ckpt.write_bytes(b"weights")
            args = ["publish", str(out), str(ckpt), "--family", "krea2", "--drive", str(drive), "--comfy", str(comfy)]
            assert cl.main(args) == 0
            ckpt.write_bytes(b"better weights")
            assert cl.main(args) == 0  # republishing replaces, never duplicates
            root = drive / cl.LORA_FOLDER
            assert (root / "krea2" / "aboli_v1.safetensors").read_bytes() == b"better weights"
            assert (comfy / "models" / "loras" / "krea2" / "aboli_v1.safetensors").read_bytes() == b"better weights"
            cat = json.loads((root / "image_loras.json").read_text())
            mine = [e for e in cat["loras"] if e["file"] == "aboli_v1.safetensors"]
            assert len(mine) == 1 and mine[0]["trigger"] == "ab0l1 woman" and mine[0]["family"] == "krea2"
            # the server swaps an older-version catalogue for the example, which would drop the entry
            assert cat["version"] == json.loads(cl.EXAMPLE_LORAS.read_text())["version"]

    def test_no_drive_is_refused_before_anything_is_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "manifest.json").write_text(json.dumps({"character": "Aboli", "trigger": "t", "shots": {}}))
            ckpt = pathlib.Path(tmp, "a.safetensors")
            ckpt.write_bytes(b"w")
            assert cl.main(["publish", tmp, str(ckpt), "--family", "krea2", "--drive", tmp + "/nope"]) == 1


if __name__ == "__main__":
    unittest.main()

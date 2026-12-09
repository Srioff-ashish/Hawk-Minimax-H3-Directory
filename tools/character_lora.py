#!/usr/bin/env python3
"""Build a character LoRA training set from the Hawk character library, then the trainer config.

    export HAWK_URL=https://<your-tunnel> HAWK_TOKEN=<token>
    python tools/character_lora.py dataset Aboli --out datasets/aboli            # prints the cost; add --yes to spend it
    python tools/character_lora.py sheet datasets/aboli                          # review sheets; delete bad images
    python tools/character_lora.py config datasets/aboli --model <path> --arch <arch>
    python tools/character_lora.py publish datasets/aboli <checkpoint.safetensors> --family krea2

dataset: one Seedream 5.5 image per shot from the character's FACE picture only (the first identity picture), the body
from the character's facts in words, so no single outfit or room is learned as part of her. Each image gets a caption
file: the trigger word plus the shot (framing, outfit, place, light, expression), never her identity, so the identity is
what the trigger comes to mean. Resumable: rerun the same command after a stop (Atlas out of credit, tunnel drop) and it
carries on from the next shot. Images are filed in the character's collection, tagged lora-dataset.

Real people: a character whose identity pictures trace to an upload not checked as unidentifiable, or to an image known
to copy a real person, is refused. A LoRA is a face with no lineage left, so this is checked before anything is spent.

config: an ai-toolkit config sized to the images left after review (about 90 steps an image). The model block is yours
to fill: --model and --arch must match what your installed ai-toolkit supports for the base (see its config/examples).
With Google Drive mounted, checkpoints are written to Drive, so a runtime that ends mid-training keeps them.

publish: the picked checkpoint goes to Drive (Hawk H3/LoRAs/<family>/) with its entry in the image LoRA catalogue kept
there. The Colab notebook installs both at every start (hawk_colab.restore_loras), so the LoRA is permanent. On a
runtime with ComfyUI it is also installed right away, no restart needed.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request

try:  # python.org builds on macOS ship without system CA certificates
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    CTX = ssl.create_default_context()

DRIVE_ROOT = "/content/drive/MyDrive"
LORA_FOLDER = "Hawk H3/LoRAs"  # hawk_colab.LORA_FOLDER: what the notebook installs at every start
EXAMPLE_LORAS = pathlib.Path(__file__).resolve().parent.parent / "deploy" / "image_loras.example.json"
PRICE = 0.0245  # Seedream 5.5 text-to-image/edit, one 2K image
ENGINE = "seedream-5.5"

# Images known to copy a real person's photo though nothing in their lineage says so (text-to-image "reproductions",
# re-uploads). Uploads that checked identifiable are caught by provenance; these are not.
DENY = {"379765f48bb7", "62255c686e99", "e4057735bb85", "05d1a61e0ff7", "de32bb1cd70f", "4dfc3e601fdb",
        "73f2ba54aaed", "605e599efbdb"}

SIZES = {"close": "2048x2048", "half": "1664x2496", "full": "1664x2496", "wide": "2496x1664"}
FRAMINGS = [  # (key, caption, prompt)
    ("close", "close-up portrait, facing the camera", "Close-up portrait of her face and shoulders, facing the camera"),
    ("close", "close-up, three-quarter view", "Close-up of her face and shoulders in three-quarter view"),
    ("close", "close-up, side profile", "Close-up of her face in left side profile"),
    ("half", "medium shot", "Waist-up shot"),
    ("full", "full-body shot, standing, front view", "Full-body shot, head to toe, standing, facing the camera"),
    ("full", "full-body shot, side view", "Full-body shot, head to toe, standing side-on"),
    ("full", "full-body shot from behind, looking back", "Full-body shot from behind, head to toe, looking back over her shoulder"),
    ("full", "full-body shot, sitting", "Full-body shot, head to toe, sitting"),
    ("wide", "lying down, full body", "Full-body shot of her lying on her side, propped on one elbow"),
    ("half", "medium shot, looking away", "Waist-up shot, looking off to the side"),
]
OUTFITS = [  # (caption, prompt); a few nude so her body is learned, never her signature look more than twice
    ("white cotton t-shirt and blue jeans", "a plain white cotton t-shirt and blue jeans"),
    ("black evening gown", "a sleek black evening gown"),
    ("nude", "nothing: she is fully nude"),
    ("red silk saree", "a red silk saree with a gold border and a short-sleeved blouse"),
    ("grey sports bra and leggings", "a grey sports bra and black leggings"),
    ("white linen shirt dress", "a white linen shirt dress"),
    ("nude", "nothing: she is fully nude"),
    ("black lace lingerie", "black lace lingerie"),
    ("green salwar kameez", "a green salwar kameez with a dupatta"),
    ("denim jacket over a black top", "a denim jacket over a black top and a skirt"),
    ("silk robe", "a loose silk robe"),
    ("nude", "nothing: she is fully nude"),
]
SETTINGS = ["plain grey studio backdrop", "city street", "kitchen", "bedroom", "beach", "office", "garden",
            "cafe", "hotel room", "rooftop at dusk", "living room", "library"]
LIGHTS = ["soft daylight", "warm evening light", "hard flash", "overcast light", "lamp light", "window light"]
EXPRESSIONS = ["smiling", "neutral expression", "laughing", "serious expression", "soft smile", "mouth slightly open",
               "playful smirk", "eyes closed"]
# words that describe who she is: they belong to the trigger, never to a caption
IDENTITY_WORDS = ("skin", "hair", "bindi", "cheekbone", "breast", "bust", "hips", "waist", "figure", "lips",
                  "jaw", "complexion", "fair", "curvy", "hourglass")


def shot(i: int) -> dict:
    """The i-th shot of the set: framing, outfit, place, light and expression cycled at different strides."""
    fr = FRAMINGS[i % len(FRAMINGS)]
    out = OUTFITS[(i * 5) % len(OUTFITS)]
    place = SETTINGS[(i * 7) % len(SETTINGS)]
    light = LIGHTS[(i * 3) % len(LIGHTS)]
    expr = EXPRESSIONS[(i * 5) % len(EXPRESSIONS)]
    return {"size": SIZES[fr[0]],
            "caption": f"{fr[1]}, {out[0]}, {place}, {light}, {expr}",
            "prompt": f"{fr[2]}. She wears {out[1]}. Setting: {place}. Lighting: {light}. Expression: {expr}."}


def caption(trigger: str, i: int) -> str:
    return f"{trigger} woman, {shot(i)['caption']}"


def gate_problems(provenances: list[dict]) -> list[str]:
    """Why these identity pictures must not become a LoRA; empty means they may."""
    problems = []
    for prov in provenances:
        chain = prov.get("chain") or []
        if prov.get("upload_roots"):
            problems.append(f"{prov['id']}: traces to upload(s) not checked as unidentifiable: "
                            f"{', '.join(prov['upload_roots'])}")
        denied = sorted({row["id"] for row in chain} & DENY | ({prov["id"]} & DENY))
        if denied:
            problems.append(f"{prov['id']}: built on image(s) that copy a real person: {', '.join(denied)}")
        missing = [row["id"] for row in chain if row.get("type") == "missing"]
        if missing:
            problems.append(f"{prov['id']}: lineage can't be checked, missing ancestor(s): {', '.join(missing)}")
    return problems


# --- server -------------------------------------------------------------------------------------------------------

def api(method: str, path: str, body: dict | None = None, timeout: int = 300):
    url = os.environ["HAWK_URL"].rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {os.environ['HAWK_TOKEN']}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        try:
            return json.loads(err.read())
        except ValueError:
            return {"error": f"HTTP {err.code}"}


def download(asset_id: str, size: int, dest: pathlib.Path) -> None:
    """Resumable: the tunnel cuts big files, so keep asking for the rest until the size matches."""
    url = f"{os.environ['HAWK_URL'].rstrip('/')}/v1/assets/{asset_id}/file"
    for _ in range(8):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= size:
            return
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['HAWK_TOKEN']}",
                                                   "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=300, context=CTX) as resp, open(dest, "ab" if resp.status == 206 else "wb") as f:
                while chunk := resp.read(1 << 16):
                    f.write(chunk)
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"  download interrupted ({err}), resuming", file=sys.stderr)
            time.sleep(3)
    if not dest.exists() or dest.stat().st_size < size:
        raise RuntimeError(f"could not download {asset_id} in full")


# --- commands -----------------------------------------------------------------------------------------------------

def cmd_dataset(a) -> int:
    char = api("GET", f"/v1/characters/{a.character}")
    if "identity_asset_ids" not in char:
        print(f"No character {a.character!r}: {char}", file=sys.stderr)
        return 1
    ids = char["identity_asset_ids"]
    problems = gate_problems([api("GET", f"/v1/assets/{i}/provenance") for i in ids])
    if problems:
        print("Refused: this tool doesn't train LoRAs on characters derived from real people.", file=sys.stderr)
        print("\n".join("  " + p for p in problems), file=sys.stderr)
        return 2
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {
        "character": char["name"], "trigger": a.trigger, "face": ids[0], "shots": {}}
    todo = [i for i in range(a.count) if str(i) not in man["shots"]]
    print(f"{char['name']}: {len(todo)} of {a.count} images to make, about ${len(todo) * PRICE:.2f} on Atlas.")
    if not todo:
        return 0
    if not a.yes:
        print("Add --yes to go ahead.")
        return 0
    facts = char.get("facts", "")
    for i in todo:
        s = shot(i)
        prompt = (f"A photo of this exact same woman from the reference picture: keep her face identical. {facts} "
                  f"{s['prompt']} Realistic photo from a real camera, natural skin texture with pores, no retouching. "
                  f"She is the only person in the picture.")
        res = api("POST", "/v1/images", {"engine": ENGINE, "n": 1, "size": s["size"],
                                         "reference_asset_ids": [ids[0]], "prompt": prompt})
        if not res.get("assets"):
            print(f"Stopped at shot {i}: {res.get('error') or res}. Rerun to carry on.", file=sys.stderr)
            break
        asset = res["assets"][0]
        name = f"{i:03d}_{asset['id']}"
        download(asset["id"], asset["size"], out / f"{name}.png")
        (out / f"{name}.txt").write_text(caption(man["trigger"], i) + "\n")
        man["shots"][str(i)] = {"asset_id": asset["id"], "file": f"{name}.png", "caption": caption(man["trigger"], i)}
        man_path.write_text(json.dumps(man, indent=1))
        api("POST", "/v1/assets/bulk", {"ids": [asset["id"]], "action": "move", "collection": char["name"]})
        api("POST", "/v1/assets/bulk", {"ids": [asset["id"]], "action": "tag", "tags": ["lora-dataset"]})
        print(f"  {name}  {s['caption']}")
    print(f"Done: {len(man['shots'])} images in {out}. Next: python tools/character_lora.py sheet {out}")
    return 0


def kept(out: pathlib.Path) -> list[dict]:
    man = json.loads((out / "manifest.json").read_text())
    return [s for _, s in sorted(man["shots"].items(), key=lambda kv: int(kv[0])) if (out / s["file"]).exists()]


def cmd_sheet(a) -> int:
    out = pathlib.Path(a.out)
    shots = kept(out)
    for n in range(0, len(shots), 16):
        part = shots[n:n + 16]
        res = api("POST", "/v1/sheets/compose", {"asset_ids": [s["asset_id"] for s in part], "columns": 4,
                                                 "fit": "contain", "border": 12, "background": "white"})
        sheet = res.get("sheet") or res
        if "id" not in sheet:
            print(f"Sheet failed: {res}", file=sys.stderr)
            return 1
        dest = out / f"review_{n // 16 + 1}.png"
        dest.unlink(missing_ok=True)
        download(sheet["id"], sheet["size"], dest)
        print(f"{dest}  (reading order: {', '.join(s['file'].split('_')[0] for s in part)})")
    print("Delete the .png AND .txt of any image whose face drifted, then run config.")
    return 0


def to_yaml(value, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        return "".join(f"{pad}{k}:" + (f"\n{to_yaml(v, indent + 1)}" if isinstance(v, (dict, list)) and v
                                       else f" {json.dumps(v)}\n") for k, v in value.items())
    return "".join(f"{pad}-" + (f"\n{to_yaml(v, indent + 1)}" if isinstance(v, (dict, list))
                                else f" {json.dumps(v)}\n") for v in value)


def cmd_config(a) -> int:
    out = pathlib.Path(a.out).resolve()
    man = json.loads((out / "manifest.json").read_text())
    n = len(kept(out))
    if n < 15:
        print(f"Only {n} images left; train on at least 15 (25-40 is better).", file=sys.stderr)
        return 1
    steps = min(4000, max(1500, n * 90))
    name = a.name or f"{man['character'].lower()}_v1"
    t = man["trigger"]
    cfg = {"job": "extension", "config": {"name": name, "process": [{
        "type": "sd_trainer", "training_folder": training_folder(out, a.drive), "device": "cuda:0", "trigger_word": t,
        "network": {"type": "lora", "linear": a.rank, "linear_alpha": a.rank},
        "save": {"dtype": "float16", "save_every": 250, "max_step_saves_to_keep": 8},
        "datasets": [{"folder_path": str(out), "caption_ext": "txt", "caption_dropout_rate": 0.05,
                      "resolution": [768, 1024]}],
        "train": {"batch_size": 1, "steps": steps, "gradient_accumulation_steps": 1, "train_unet": True,
                  "train_text_encoder": False, "gradient_checkpointing": True, "optimizer": "adamw8bit",
                  "lr": a.lr, "dtype": "bf16"},
        "model": {"name_or_path": a.model, "arch": a.arch},
        "sample": {"sample_every": 250, "width": 832, "height": 1216, "seed": 42, "sample_steps": 25, "prompts": [
            f"{t} woman, close-up portrait, smiling, soft daylight",
            f"{t} woman, full-body shot, red dress, city street at night",
            f"{t} woman, sitting in a cafe, white shirt, window light, laughing",
            f"{t} woman, full-body shot, nude, bedroom, lamp light"]},
    }]}}
    path = out / f"{name}.yaml"
    path.write_text(to_yaml(cfg))
    print(f"{path}: {n} images, {steps} steps, rank {a.rank}. Check the model block against your ai-toolkit, then:")
    print(f"  python run.py {path}")
    print("Pick the checkpoint where her face is locked but outfits and places still change, then:")
    print(f"  python tools/character_lora.py publish {out} <checkpoint.safetensors> --family <family> --name {name}")
    return 0


def training_folder(out: pathlib.Path, drive: str) -> str:
    """On Drive when it is mounted, so checkpoints outlive the runtime; beside the dataset otherwise."""
    return str(pathlib.Path(drive, LORA_FOLDER, "training") if os.path.isdir(drive) else out / "output")


def lora_entry(man: dict, name: str, family: str) -> dict:
    return {"file": f"{name}.safetensors", "label": man["character"], "family": family, "kind": "other",
            "trigger": f"{man['trigger']} woman", "strength": 0.9, "range": [0.7, 1.1],
            "notes": f"Character LoRA for {man['character']}."}


def add_to_catalogue(path: pathlib.Path, entry: dict) -> None:
    """Add or replace one entry. A new catalogue starts from the example: one without its version is replaced wholesale."""
    data = json.loads((path if path.exists() else EXAMPLE_LORAS).read_text())
    data["loras"] = [e for e in data.get("loras", []) if e.get("file") != entry["file"]] + [entry]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))  # in place, never renamed over: the server reaches it through a link


def cmd_publish(a) -> int:
    out = pathlib.Path(a.out)
    man = json.loads((out / "manifest.json").read_text())
    src = pathlib.Path(a.checkpoint)
    if not src.is_file() or src.suffix != ".safetensors":
        print(f"{src} is not a .safetensors file", file=sys.stderr)
        return 1
    root = pathlib.Path(a.drive, LORA_FOLDER)
    if not pathlib.Path(a.drive).is_dir():
        print(f"{a.drive} isn't there: mount Google Drive (or pass --drive with its path on this machine).", file=sys.stderr)
        return 1
    name = a.name or f"{man['character'].lower()}_v1"
    dest = root / a.family / f"{name}.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    entry = lora_entry(man, name, a.family)
    add_to_catalogue(root / "image_loras.json", entry)
    print(f"Saved {dest} and its catalogue entry (trigger '{entry['trigger']}').")
    comfy = pathlib.Path(a.comfy, "models", "loras")
    if comfy.is_dir():  # installed now too; the notebook does it at every later start
        (comfy / a.family).mkdir(exist_ok=True)
        shutil.copyfile(src, comfy / a.family / dest.name)
        print(f"Installed in {comfy / a.family}; usable now.")
    else:
        print("It installs at the next notebook start.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset", help="make the training images and captions")
    d.add_argument("character")
    d.add_argument("--out", required=True)
    d.add_argument("--count", type=int, default=40, help="images to make; expect to delete about a quarter")
    d.add_argument("--trigger", default="", help="default: the name with o/i/e as 0/1/3, e.g. ab0l1")
    d.add_argument("--yes", action="store_true")
    s = sub.add_parser("sheet", help="review sheets of what is left")
    s.add_argument("out")
    c = sub.add_parser("config", help="write the ai-toolkit config")
    c.add_argument("out")
    c.add_argument("--model", required=True, help="base model path or repo, as your ai-toolkit expects")
    c.add_argument("--arch", required=True, help="ai-toolkit arch name for that base")
    c.add_argument("--rank", type=int, default=16)
    c.add_argument("--lr", type=float, default=1e-4)
    c.add_argument("--name", default="")
    c.add_argument("--drive", default=DRIVE_ROOT, help="Google Drive's path on the training machine")
    u = sub.add_parser("publish", help="keep a trained LoRA on Drive so every notebook start installs it")
    u.add_argument("out", help="the dataset folder (for the name and trigger)")
    u.add_argument("checkpoint")
    u.add_argument("--family", required=True, help="the base it was trained for, e.g. krea2")
    u.add_argument("--name", default="")
    u.add_argument("--drive", default=DRIVE_ROOT, help="Google Drive's path on this machine")
    u.add_argument("--comfy", default="/content/ComfyUI")
    a = p.parse_args(argv)
    if a.cmd == "dataset" and not a.trigger:
        a.trigger = a.character.lower().translate(str.maketrans("oie", "013"))
    if a.cmd in ("dataset", "sheet") and not (os.environ.get("HAWK_URL") and os.environ.get("HAWK_TOKEN")):
        p.error("set HAWK_URL and HAWK_TOKEN")
    return {"dataset": cmd_dataset, "sheet": cmd_sheet, "config": cmd_config, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

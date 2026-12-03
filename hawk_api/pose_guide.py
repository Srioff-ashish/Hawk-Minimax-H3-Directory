"""The sex-position guide (guides/poses.md), for whoever writes an explicit prompt: the planner, the agent and MCP.

Video and image models know no position names, so a prompt that says "full nelson" gets whatever the model
guesses. The guide spells each position out as body geometry, camera and motion. The planner gets the relevant
entries added to its brief when the brief is sexual; the agent and MCP clients look them up with pose_guide.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guides", "poses.md")
#: A brief that says any of these is a sex scene even when it names no position. Words with an everyday meaning
#: ("cock" the bird, "Dick" the name, "cum laude", a plot that "thrusts") are left out.
SEXUAL = re.compile(r"\b(sex|sexual|having sex|\w*fuck\w*|penetrat\w*|anal|vagina\w*|vulva|pussy|penis|his cock|"
                    r"his dick|\d+[- ]?inch (?:cock|dick|penis)|deep ?throat\w*|blow ?jobs?|blowjob|handjob|titjob|oral sex|cunnilingus|fellatio|nsfw|porn\w*|orgasm\w*|cumming|"
                    r"cumshot|creampie|intercourse|rides him|riding him|sucks him|double penetration|threesome)\b", re.IGNORECASE)
#: Position names that are also everyday words: a butterfly tattoo, a candle-lit room, a cowgirl at a rodeo, a doggy
#: in the park. They pick a position only in a brief that is already sexual; on their own they mean nothing here.
EVERYDAY = frozenset({"butterfly", "candle", "carry", "riding", "cowgirl", "doggy", "pretzel", "flatiron", "face down",
                      "bent over", "legs up", "one leg up", "lotus", "ballerina", "bellarina", "bridge", "the bridge",
                      "chairman", "the chairman", "caboose", "seashell", "sea shell", "tabletop", "table top",
                      "on the table", "corkscrew", "wheelbarrow", "leap frog", "leapfrog", "valedictorian",
                      "pinball wizard", "upstanding citizen", "stand and deliver", "on all fours", "woman on top",
                      "man on top", "missionary", "half folded", "carrying", "69", "sixty nine",
                      "piledriver", "pile driver", "anvil", "deep impact", "knees to chest", "knees out",
                      "standing split", "standing face to face", "standing against the wall", "frog legs",
                      "closed leg", "legs on shoulders", "on his lap", "bullseye", "bull s eye", "bulls eye", "king of clubs",
                      "sandwich", "sidesaddle", "wishbone", "northern exposure", "southern exposure", "standard dp",
                      "reverse right angle", "missionary double"})
#: An everyday name followed by one of these describes a thing, not a position: "candle-lit", "butterfly tattoo".
NOT_A_POSE = re.compile(r"^(?:-|\s+)(?:lit|light|lights|tattoo|tattoos|print|necklace|earrings?|stand|shop|wings?|"
                        r"clip|sleeves?|garden|holder|flame|wax|race|hat|boots?)\b", re.IGNORECASE)


def _as_pose(text: str, name: str) -> bool:
    """Whether an everyday name is used as a position somewhere in the text, not only as a thing."""
    pattern = r"\b" + r"[\s\-]+".join(map(re.escape, name.split())) + r"\b"
    return any(not NOT_A_POSE.match(text[m.end():]) for m in re.finditer(pattern, text, re.IGNORECASE))


#: When a sexual brief names no position, the planner gets these in full and only the names of the rest:
#: the whole guide is too long to send with every plan.
CORE = ("missionary", "doggy", "cowgirl", "reverse-cowgirl", "prone-bone", "standing-doggy", "wall-lift", "lotus")


#: Words too common in position names to pick one out by themselves.
FILLER = frozenset({"with", "from", "under", "position", "style", "legs", "knees", "missionary", "variations"})


@dataclass(frozen=True)
class Pose:
    key: str
    name: str
    aliases: tuple[str, ...]
    text: str  # the entry's lines after the heading, as written

    def view(self) -> dict:
        return {"key": self.key, "name": self.name, "aliases": list(self.aliases), "guide": self.text}


_cache: tuple[float, str, list[Pose]] | None = None


def load() -> tuple[str, list[Pose]]:
    """(the rules every position shares, the positions). Re-read when the file changes, so it can be edited live."""
    global _cache
    stamp = os.path.getmtime(PATH)
    if _cache and _cache[0] == stamp:
        return _cache[1], _cache[2]
    with open(PATH, encoding="utf-8") as handle:
        text = handle.read()
    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    rules, poses = "", []
    for section in sections[1:]:
        heading, _, body = section.partition("\n")
        if " — " not in heading:  # "Rules for every position"
            rules = body.strip()
            continue
        key, name = (part.strip() for part in heading.split(" — ", 1))
        lines = body.strip().splitlines()
        aliases = ()
        if lines and lines[0].startswith("aliases:"):
            aliases = tuple(a.strip().lower() for a in lines[0][len("aliases:"):].split(",") if a.strip())
            lines = lines[1:]
        poses.append(Pose(key, name, aliases, "\n".join(lines).strip()))
    _cache = (stamp, rules, poses)
    return rules, poses


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def mentioned(text: str, asked: bool = False) -> list[Pose]:
    """Positions a brief names, by key or alias. The longest name wins where one contains another, so "standing
    full nelson" picks the standing entry rather than every full nelson."""
    _, poses = load()
    haystack = f" {_norm(text)} "
    found = {pose.key: [n for n in {_norm(pose.key), *(_norm(a) for a in pose.aliases)} if n and f" {n} " in haystack]
             for pose in poses}
    # A brief is sexual when it says so, or when it names a position by a name nothing else means ("mating press").
    # asked: the text is a position lookup (the pose_guide tool), so every name means the position.
    sexual = asked or bool(SEXUAL.search(text or "")) or any(n not in EVERYDAY for names in found.values() for n in names)
    matched: dict[str, str] = {}  # pose key -> the longest of its names found in the text
    for pose in poses:
        names = [n for n in found[pose.key] if n not in EVERYDAY or asked or (sexual and _as_pose(text, n))]
        if names:
            matched[pose.key] = max(names, key=len)
    # A name found only inside a longer found name does not count: "full nelson" inside "standing full nelson".
    keep = {key for key, name in matched.items()
            if not any(other != key and name != longer and f" {name} " in f" {longer} "
                       for other, longer in matched.items())}
    return [pose for pose in poses if pose.key in keep]


def lookup(query: str | None = None) -> dict:
    """The pose_guide tool: one position (or a few) by name, or the index when no name is given."""
    rules, poses = load()
    if not query or not query.strip():
        return {"rules": rules,
                "positions": [{"key": p.key, "name": p.name, "aliases": list(p.aliases)} for p in poses],
                "note": "Call pose_guide again with a position's name for its full description."}
    found = mentioned(query, asked=True)
    if not found:  # a partial word: "nelson", "cowgirl"
        words = {w for w in _norm(query).split() if len(w) > 3 and w not in FILLER}
        found = [p for p in poses if words & set(_norm(" ".join((p.key, p.name, *p.aliases))).split())]
    if not found:
        return {"rules": rules, "error": f"No position matches {query!r}.",
                "positions": [p.name for p in poses]}
    return {"rules": rules, "positions": [p.view() for p in found]}


STATUS_PATH = os.path.join(os.path.dirname(PATH), "pose_status.json")
#: Studio's picker tabs, in order; a position goes in the first group whose test it passes.
GROUPS = ("Two men", "Oral", "Standing", "Solo", "Couple")


def _tags(pose: Pose) -> list[str]:
    line = _field(pose, "tags")
    return [t.strip() for t in line.split(",") if t.strip()]


def _group(pose: Pose, tags: list[str]) -> str:
    words = " ".join(tags).lower()
    if pose.key.startswith("dp-") or "threesome" in words or "group sex" in words or "double penetration" in words:
        return "Two men"
    if re.search(r"\b(oral|cunnilingus|fellatio|blowjob|face sitting|sixty|69)\b", words):
        return "Oral"
    if "standing" in words or "lift" in words or "suspended" in words:
        return "Standing"
    if pose.key.startswith("solo") or "solo" in words:
        return "Solo"
    return "Couple"


def _frame(pose: Pose) -> str:
    """The video frame an entry asks for ("16:9" for lying-down positions), or "" when any frame will do."""
    match = re.search(r"\b(16:9|9:16|1:1)\b", _field(pose, "frame"))
    return match.group(1) if match else ""


def _status() -> dict:
    """Pose-test results per position (badges only: never sent to a model). Missing or broken file: no badges."""
    try:
        with open(STATUS_PATH, encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("positions", {}) if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def index(query: str | None = None) -> dict:
    """Studio's pose picker: every position with its tags, group and test badge, or only those a search matches."""
    _, poses = load()
    status = _status()
    groups = [g for g in GROUPS if any(_group(p, _tags(p)) == g for p in poses)]
    if query and query.strip():
        found = {p.key for p in mentioned(query, asked=True)}
        words = [w for w in _norm(query).split() if w]
        poses = [p for p in poses if p.key in found
                 or all(w in _norm(" ".join((p.key, p.name, *p.aliases, *_tags(p)))) for w in words)]
        # A position whose own name or alias says it all comes first: "kneeling blowjob" is that entry, not the
        # three-man spit roast whose tags happen to hold both words.
        named = lambda p: all(w in _norm(" ".join((p.key, p.name, *p.aliases))) for w in words)
        poses.sort(key=lambda p: (not named(p), p.key not in found))
    rows = []
    for pose in poses:
        tags = _tags(pose)
        result = status.get(pose.key) or {}
        rows.append({"key": pose.key, "name": pose.name, "aliases": list(pose.aliases), "tags": tags,
                     "group": _group(pose, tags), "status": result.get("beta5", "untested"),
                     "note": result.get("note", ""), "frame": _frame(pose)})
    return {"positions": rows, "groups": groups, "total": len(load()[1])}


def entry(key: str) -> dict | None:
    """One position in full, for the picker's detail view."""
    _, poses = load()
    pose = next((p for p in poses if p.key == key), None)
    if pose is None:
        return None
    tags = _tags(pose)
    result = _status().get(pose.key) or {}
    fields = {name: _field(pose, name) for name in ("her", "him", "hands", "faces", "camera", "pov", "motion",
                                                     "watch", "prompt")}
    return {**pose.view(), "tags": tags, "group": _group(pose, tags), "fields": fields, "frame": _frame(pose),
            "status": result.get("beta5", "untested"), "note": result.get("note", "")}


def _field(pose: Pose, name: str) -> str:
    return next((line[len(name) + 1:].strip() for line in pose.text.splitlines() if line.startswith(f"{name}:")), "")


def planner_note(brief: str) -> str:
    """What the planner gets beside a sexual brief: the shared rules plus the positions it names, or the core
    positions (and the rest by name) when it names none. "" for any other brief -- a butterfly tattoo or a
    candle-lit room is not a position."""
    found = mentioned(brief)
    if not found and not SEXUAL.search(brief or ""):
        return ""
    rules, poses = load()
    if found:
        body = "\n\n".join(f"{p.name}\n{p.text}" for p in found)
    else:  # no position named: the core ones' ready sentence and pitfall, and the rest by name to keep the brief short
        core = [p for p in poses if p.key in CORE]
        body = "\n\n".join(f"{p.name}\n{_field(p, 'prompt')}\nTags: {_field(p, 'tags')}\nWatch: {_field(p, 'watch')}" for p in core)
        body += ("\n\nOther positions (name one in the brief to get its full geometry): "
                 + ", ".join(p.name.split(" (")[0] for p in poses if p.key not in CORE) + ".")
    return ("POSITION GUIDE (the video model knows no position names: write each position as this geometry, one "
            f"position per segment):\n{rules}\n\n{body}")


def image_note(prompt: str, limit: int = 3, motion: bool = False) -> str:
    """The geometry an image prompt needs when it names a position: each named position's ready sentence and its
    camera, so "mating press" reaches the image model as bodies and an angle instead of a name it does not know.
    "" when no position is named (the same rules as the planner: an everyday word alone is not a position), and
    a position whose sentence is already in the prompt is not repeated. A DP entry wins over the two-person one
    it builds on ("doggy DP ... on all fours" is the DP position, not plain doggy as well)."""
    found = mentioned(prompt)
    if any(p.key.startswith("dp-") for p in found):
        found = [p for p in found if p.key.startswith("dp-")]
    found = [p for p in found if _field(p, "prompt")[:60] not in (prompt or "")][:limit]
    if not found:
        return ""
    return " Position geometry (follow it exactly): " + " ".join(
        f"{p.name}: {_field(p, 'prompt')} Camera: {_field(p, 'camera')}"
        + (f" Motion: {_field(p, 'motion')}" if motion else "") for p in found)


_SEGMENT_BREAK = re.compile(r"(^\s*-{3,}\s*$)", re.MULTILINE)


def script_note(script: str) -> str:
    """A hand-written script (Studio's Generate video, render_film script=) with the geometry, camera and motion
    of the one position each segment names added at the segment's end. The writer's text is kept as written;
    a segment naming no position, or already carrying the guide's sentence, is left alone."""
    blocks = _SEGMENT_BREAK.split(script or "")
    for index, block in enumerate(blocks):
        if index % 2 == 0 and block.strip():  # the separators sit at the odd indices
            note = image_note(block, limit=1, motion=True).strip()
            if note:
                blocks[index] = f"{block.rstrip()}\n{note}\n"
    return "".join(blocks)

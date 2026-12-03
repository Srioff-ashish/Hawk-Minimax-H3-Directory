"""Director scripts: parse a plan into segments, then resolve each into a render job.

A script is either JSON (what HawkH3StoryPlanner emits, or hand-written) or
plain-text blocks separated by a line of ``---``. Everything in this module is
pure Python so ``tests/test_script.py`` runs without ComfyUI or torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace

FPS = 24
#: 362 frames -- the top of H3's trained range.
MAX_SECONDS = 15.1
#: What a segment is actually allowed. Segments past 12 s crash ComfyUI natively on the Blackwell pod
#: (inside the sampler, no Python error), so the default stops short of the trained range. Set
#: HAWK_MAX_SEGMENT_SECONDS=15 once that is fixed; it is read by ComfyUI and the API alike.
DEFAULT_SEGMENT_CAP = 12.0


def max_segment_seconds() -> float:
    try:
        value = float(os.environ.get("HAWK_MAX_SEGMENT_SECONDS", "") or DEFAULT_SEGMENT_CAP)
    except ValueError:
        value = DEFAULT_SEGMENT_CAP
    return min(max(value, 1.0), 15.0)
MIN_FRAMES = 5
#: Per-kind caps. Pictures and poses both travel as H3 reference images, so a
#: segment may send at most MAX_IMAGES of them combined.
LIMITS = {"Picture": 9, "Pose": 9, "Video": 3, "Audio": 3}
MAX_IMAGES = 9

#: Appended to a segment that sends pose references; {tags} becomes their picture tags.
DEFAULT_POSE_INSTRUCTION = (
    "Pose reference {tags}: a body-pose guide only, never a frame to reproduce. Take only the body "
    "pose, limb and hand positions and head angle. Do not take identity, face, hair, clothing, colours, "
    "lighting, style, background or camera framing from any pose reference, and never show the pose "
    "image itself in any frame; the scene, people and framing stay as described."
)

#: continuity mode -> trailing frames of the previous segment re-anchored at frame 0.
#: Multi-frame guides must sit on H3's 17k+5 grid, hence 5 / 22 / 39.
CONTINUITY_FRAMES = {"off": 0, "last_frame": 1, "tail_5": 5, "tail_22": 22, "tail_39": 39}
CONTINUITY_MODES = list(CONTINUITY_FRAMES)
MAX_TAIL_FRAMES = max(CONTINUITY_FRAMES.values())

_CONTINUITY_ALIASES = {
    "none": "off",
    "cut": "off",
    "hard_cut": "off",
    "hardcut": "off",
    "last": "last_frame",
    "frame": "last_frame",
    "tail": "tail_22",
    "5": "tail_5",
    "22": "tail_22",
    "39": "tail_39",
}


class ScriptError(ValueError):
    """A script problem, worded for the node's error popup."""


@dataclass
class Segment:
    prompt: str
    title: str = ""
    duration: float | None = None
    #: 1-based numbers of the connected references; None means all of them.
    pictures: list[int] | None = None
    videos: list[int] | None = None
    audios: list[int] | None = None
    #: None means the poses the prompt mentions.
    poses: list[int] | None = None
    seed: int | None = None
    #: None inherits the Director's continuity setting.
    continuity: str | None = None
    #: A connected picture (1-based) the segment starts / ends on exactly, or None.
    first_frame: int | None = None
    last_frame: int | None = None


@dataclass
class Script:
    segments: list[Segment]
    style: str = ""

    def to_json(self, warnings: list[str] | None = None, references_to_make: list[dict] | None = None) -> str:
        data: dict = {"style": self.style, "segments": [asdict(s) for s in self.segments]}
        if warnings:
            data["warnings"] = list(warnings)  # informational; parse_script ignores it
        if references_to_make:
            data["references_to_make"] = list(references_to_make)  # stills to generate before the render
        return json.dumps(data, indent=2, ensure_ascii=False)


@dataclass
class Job:
    """One segment, fully resolved: exactly what gets encoded and sampled."""

    index: int
    title: str
    #: Final encoder text: style + prompt (+ pose instruction), tags renumbered for this segment.
    prompt: str
    seconds: float
    frames: int
    pictures: list[int]
    videos: list[int]
    audios: list[int]
    #: Sent as reference images after the pictures.
    poses: list[int]
    seed: int
    #: Frames of the previous segment anchored at frame 0 (0 for the first segment).
    tail_frames: int
    warnings: list[str] = field(default_factory=list)
    #: Connected picture numbers anchored exactly at the first / last frame; 0 for none.
    first_frame: int = 0
    last_frame: int = 0


# ----------------------------------------------------------------------- frames


def align_frame_count(n: int) -> int:
    """Snap up to H3's 17k+5 frame grid (124 = ~5s, 362 = ~15s at 24 fps)."""
    n = max(MIN_FRAMES, int(n))
    return n + (5 - n % 17) % 17


def frames_for_seconds(seconds: float) -> int:
    return align_frame_count(round(float(seconds) * FPS))


# ---------------------------------------------------------------------- parsing


def parse_script(text: str) -> Script:
    text = (text or "").strip()
    if not text:
        raise ScriptError(
            "The script is empty. Write one prompt per segment separated by a line "
            "of ---, or connect a Hawk H3 Story Planner."
        )
    data = _load_json(text)
    script = _from_json(data) if data is not None else _from_text(text)
    if not script.segments:
        raise ScriptError("The script has no segment with prompt text.")
    return script


_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


def _load_json(text: str):
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScriptError(f"The script looks like JSON but does not parse: {exc}") from None

    # An LLM reply may wrap the JSON in a sentence. Only accept an embedded object
    # that is clearly a script, so plain prompts containing braces stay text.
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and ("segments" in data or "shots" in data) else None


def _from_json(data) -> Script:
    style = ""
    if isinstance(data, dict):
        style = str(data.get("style") or data.get("style_bible") or "").strip()
        items = data.get("segments", data.get("shots"))
        if items is None:
            raise ScriptError(
                'A JSON script needs a "segments" list, e.g. {"segments": [{"prompt": "..."}]}.'
            )
    elif isinstance(data, list):
        items = data
    else:
        raise ScriptError("A JSON script must be an object with a segments list, or a list.")
    if not isinstance(items, list):
        raise ScriptError('"segments" must be a list.')

    segments = []
    for number, item in enumerate(items, 1):
        where = f"Segment {number}"
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict):
            raise ScriptError(f"{where} must be an object or a string.")
        prompt = str(item.get("prompt") or item.get("text") or "").strip()
        if not prompt:
            raise ScriptError(f"{where} has no prompt.")
        segments.append(
            Segment(
                prompt=prompt,
                title=str(item.get("title") or "").strip(),
                duration=_parse_seconds(item.get("duration", item.get("seconds")), where),
                pictures=_parse_indices(item.get("pictures", item.get("images")), "Picture", where),
                videos=_parse_indices(item.get("videos"), "Video", where),
                audios=_parse_indices(item.get("audios"), "Audio", where),
                poses=_parse_indices(item.get("poses"), "Pose", where),
                seed=_parse_seed(item.get("seed"), where),
                continuity=_parse_continuity(item.get("continuity"), where),
                first_frame=_parse_frame(item.get("first_frame", item.get("start_frame")), where),
                last_frame=_parse_frame(item.get("last_frame", item.get("end_frame")), where),
            )
        )
    return Script(segments, style)


_SEPARATOR = re.compile(r"^\s*-{3,}\s*$", re.MULTILINE)
_HEADER = re.compile(
    r"^\s*(title|duration|seconds|pictures|images|videos|audios|poses|seed|continuity|style|first_frame|start_frame"
    r"|last_frame|end_frame)\s*:\s*(.*?)\s*$",
    re.IGNORECASE,
)


def _from_text(text: str) -> Script:
    style_parts: list[str] = []
    segments: list[Segment] = []

    for block in _SEPARATOR.split(text):
        lines = block.strip().splitlines()
        fields: dict[str, str] = {}
        index = 0
        while index < len(lines):
            if not lines[index].strip() and fields.get("_style"):
                index += 1  # blank line after a style paragraph
                continue
            match = _HEADER.match(lines[index])
            if not match:
                break
            key = match.group(1).lower()
            index += 1
            if key == "style":
                # A style header takes its own paragraph: following lines up to a blank line
                # or another header. What comes after is still this block's segment, so
                # "style: …" written straight above scene 1 never swallows scene 1.
                paragraph = [match.group(2)]
                while index < len(lines) and lines[index].strip() and not _HEADER.match(lines[index]):
                    paragraph.append(lines[index])
                    index += 1
                style_parts.append("\n".join(paragraph).strip())
                fields["_style"] = "1"
                continue
            fields[key] = match.group(2)

        prompt = "\n".join(lines[index:]).strip()
        if not prompt:
            continue

        where = f"Segment {len(segments) + 1}"
        segments.append(
            Segment(
                prompt=prompt,
                title=fields.get("title", "").strip(),
                duration=_parse_seconds(fields.get("duration", fields.get("seconds")), where),
                pictures=_parse_indices(fields.get("pictures", fields.get("images")), "Picture", where),
                videos=_parse_indices(fields.get("videos"), "Video", where),
                audios=_parse_indices(fields.get("audios"), "Audio", where),
                poses=_parse_indices(fields.get("poses"), "Pose", where),
                seed=_parse_seed(fields.get("seed"), where),
                continuity=_parse_continuity(fields.get("continuity"), where),
                first_frame=_parse_frame(fields.get("first_frame", fields.get("start_frame")), where),
                last_frame=_parse_frame(fields.get("last_frame", fields.get("end_frame")), where),
            )
        )

    return Script(segments, "\n\n".join(part for part in style_parts if part))


def _parse_seconds(value, where: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    text = str(value).strip().lower()
    text = re.sub(r"\s*(seconds|second|secs|sec|s)$", "", text)
    try:
        seconds = float(text)
    except ValueError:
        raise ScriptError(f"{where}: duration {value!r} is not a number of seconds.") from None
    if seconds <= 0:
        raise ScriptError(f"{where}: duration must be above 0 seconds.")
    return seconds


def _parse_frame(value, where: str) -> int | None:
    """'first_frame: 2' or '<Picture 2>': the connected picture a segment starts or ends on exactly."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "no", "-")):
        return None
    found = re.findall(r"\d+", str(value))
    if len(found) != 1 or isinstance(value, bool):
        raise ScriptError(f"{where}: first_frame / last_frame takes one picture number, got {value!r}.")
    number = int(found[0])
    if not 1 <= number <= LIMITS["Picture"]:
        raise ScriptError(f"{where}: picture numbers run 1-{LIMITS['Picture']}; got {number}.")
    return number


def _parse_seed(value, where: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        seed = int(str(value).strip())
    except ValueError:
        raise ScriptError(f"{where}: seed {value!r} is not a whole number.") from None
    if seed < 0:
        raise ScriptError(f"{where}: seed must be 0 or more.")
    return seed


def _parse_continuity(value, where: str) -> str | None:
    if value is None:
        return None
    text = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    if text in ("", "inherit", "default"):
        return None
    text = _CONTINUITY_ALIASES.get(text, text)
    if text not in CONTINUITY_FRAMES:
        raise ScriptError(
            f"{where}: continuity {value!r} is not one of {', '.join(CONTINUITY_MODES)}."
        )
    return text


def _parse_indices(value, kind: str, where: str) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ScriptError(f"{where}: {kind.lower()}s must be numbers, 'all' or 'none'.")
    if isinstance(value, (int, float)):
        items: list = [value]
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "all", "*"):
            return None
        if text in ("none", "no", "-"):
            return []
        items = re.findall(r"\d+", text)
    elif isinstance(value, (list, tuple)):
        items = []
        for entry in value:
            items.extend(re.findall(r"\d+", entry) if isinstance(entry, str) else [entry])
    else:
        raise ScriptError(f"{where}: {kind.lower()}s must be a list of numbers.")

    try:
        indices = sorted({int(item) for item in items})
    except (TypeError, ValueError):
        raise ScriptError(f"{where}: {kind.lower()}s must be a list of numbers.") from None
    limit = LIMITS[kind]
    bad = [i for i in indices if i < 1 or i > limit]
    if bad:
        raise ScriptError(f"{where}: {kind.lower()} numbers run 1-{limit}; got {bad}.")
    return indices


# ------------------------------------------------------------------------- tags

_TAG = re.compile(
    r"<\s*(picture|image|pose|video|audio)\s*_?(\d{1,2})\s*>"  # <Picture 1>, <image_1>, <pose_1>
    r"|@(picture|image|pose|video|audio)\s*_?(\d{1,2})\b"  # @image1, @pose2
    r"|\b(picture|image|pose|video|audio)\s+(\d{1,2})\b",  # Image 1, Pose 2
    re.IGNORECASE,
)
_KIND = {"picture": "Picture", "image": "Picture", "pose": "Pose", "video": "Video", "audio": "Audio"}


def find_tags(text: str) -> list[tuple[str, int]]:
    tags = []
    for match in _TAG.finditer(text):
        word, number = [g for g in match.groups() if g is not None]
        tags.append((_KIND[word.lower()], int(number)))
    return tags


def remap_tags(
    text: str,
    mapping: dict[str, dict[int, tuple[str, int]]],
    available: dict[str, int],
    where: str,
) -> str:
    """Normalise every reference mention to the tag H3 expects and renumber it for
    this segment. Scripts number references as they are connected; each segment only
    sends the ones it uses, so H3 sees them renumbered from 1 -- and poses, which
    travel as extra pictures, become ``<Picture k>``."""

    def replace(match: re.Match) -> str:
        word, number = [g for g in match.groups() if g is not None]
        kind, number = _KIND[word.lower()], int(number)
        target = mapping[kind].get(number)
        if target is None:
            count = available.get(kind, 0)
            noun = kind.lower()
            if number < 1 or number > count:
                raise ScriptError(
                    f"{where} mentions <{kind} {number}> but only {count} {noun}(s) are connected."
                )
            raise ScriptError(
                f"{where} mentions <{kind} {number}> but its {noun}s list leaves it out. "
                f"Add {number} to the list or remove the mention."
            )
        return "<%s %d>" % target

    return _TAG.sub(replace, text)


_LIST_FIELDS = (("pictures", "Picture"), ("poses", "Pose"), ("videos", "Video"), ("audios", "Audio"))


REFERENCE_KINDS = ("picture", "pose")
MAX_PLANNED_REFERENCES = 9


def clean_reference_plan(data, available: dict[str, int] | None = None) -> list[dict]:
    """The planner's ``references_to_make``: stills that do not exist yet, each with the job it does and a prompt
    to generate it. Numbering continues after the references already connected, so the rows say what to make and
    in which order to connect them. Malformed rows are dropped rather than failing a whole plan."""
    rows = data if isinstance(data, list) else []
    counts = {kind: (available or {}).get(kind.capitalize(), 0) for kind in REFERENCE_KINDS}
    clean: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "picture").strip().lower()
        prompt = " ".join(str(row.get("prompt") or "").split())
        if kind not in REFERENCE_KINDS or not prompt:
            continue
        counts[kind] += 1
        if counts[kind] > MAX_PLANNED_REFERENCES:
            continue
        segments = [n for n in (row.get("segments") or []) if isinstance(n, int) and n > 0]
        clean.append({
            "number": counts[kind],  # renumbered here: the model's own numbering is often off by one
            "kind": kind,
            "label": " ".join(str(row.get("label") or "").split())[:120],
            "prompt": prompt[:1500],
            "segments": sorted(set(segments)),
        })
    return clean


def reference_counts_line(available: dict[str, int]) -> str:
    """One line for an LLM: how many of each reference kind exist."""
    counts = ", ".join(f"{available.get(kind, 0)} {kind.lower()}(s)" for _, kind in _LIST_FIELDS)
    return (
        f"Connected references: {counts}. Reference lists may only use numbers up to these counts; "
        f"use [] for a kind with 0."
    )


def drop_unavailable_references(script: Script, available: dict[str, int]) -> tuple[Script, list[str]]:
    """Remove list numbers that point past the connected references -- a common LLM slip,
    such as ``poses: [4]`` with no poses connected. A number whose tag the segment (or the
    style) actually mentions is kept, so a real mistake still fails in build_jobs."""
    warnings: list[str] = []
    style_tags = set(find_tags(script.style))
    segments = []
    for index, segment in enumerate(script.segments):
        mentioned = style_tags | set(find_tags(segment.prompt))
        changes: dict[str, list[int]] = {}
        for name, kind in _LIST_FIELDS:
            chosen = getattr(segment, name)
            if chosen is None:
                continue
            count = available.get(kind, 0)
            dropped = [n for n in chosen if n > count and (kind, n) not in mentioned]
            if dropped:
                changes[name] = [n for n in chosen if n not in dropped]
                where = f"Segment {index + 1}" + (f" ({segment.title})" if segment.title else "")
                warnings.append(
                    f"{where}: removed {kind.lower()} {dropped} from its {name} list; "
                    f"only {count} {kind.lower()}(s) are connected."
                )
        segments.append(replace(segment, **changes) if changes else segment)
    return Script(segments, script.style), warnings


def add_mentioned_references(script: Script, available: dict[str, int]) -> tuple[Script, list[str]]:
    """Add connected references a segment or the style mentions but its list leaves out -- the planner's other slip:
    it writes <Picture 1> into a segment while listing only [2]. The mention is what the writer meant, so the list
    follows it. Not for hand-written scripts: there build_jobs asks the person which one they meant."""
    warnings: list[str] = []
    style_tags = find_tags(script.style)
    segments = []
    for index, segment in enumerate(script.segments):
        mentioned = style_tags + find_tags(segment.prompt)
        changes: dict[str, list[int]] = {}
        for name, kind in _LIST_FIELDS:
            chosen = getattr(segment, name)
            if chosen is None:
                continue
            count = available.get(kind, 0)
            added = sorted({n for k, n in mentioned if k == kind and 1 <= n <= count and n not in chosen})
            if added:
                changes[name] = sorted({*chosen, *added})
                where = f"Segment {index + 1}" + (f" ({segment.title})" if segment.title else "")
                warnings.append(f"{where}: added {kind.lower()} {added} to its {name} list; its text mentions them.")
        segments.append(replace(segment, **changes) if changes else segment)
    return Script(segments, script.style), warnings


def _without_unmade_references(text: str, available: dict[str, int]) -> tuple[str, list[str]]:
    """Take the stills the planner only asked for (references_to_make) back out of its segments.

    It is told never to write their numbers into a segment, yet it does: <Picture 3> in the prompt and [3, 4] in
    `pictures` with two connected. The text mentions them, so drop_unavailable_references rightly kept them, and
    the plan failed -- with Studio's plan-and-render, before any job existed. A still that doesn't exist can't be
    sent, so its tag becomes the words it was asked for with (its label) and the number leaves the list."""
    data = _load_json(text.strip())
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return text, []
    unmade: dict[tuple[str, int], str] = {}
    for item in data.get("references_to_make") or []:
        if not isinstance(item, dict):
            continue
        kind = _KIND.get(str(item.get("kind") or "picture").lower())
        try:
            number = int(item.get("number"))
        except (TypeError, ValueError):
            continue
        if kind and number > available.get(kind, 0):
            unmade[(kind, number)] = str(item.get("label") or item.get("prompt") or "").strip()[:120]
    # A number past the connected ones that it listed in a segment without asking for it is the same slip.
    for segment in data["segments"]:
        for name, kind in _LIST_FIELDS:
            for n in (segment.get(name) or []) if isinstance(segment, dict) else []:
                if isinstance(n, int) and n > available.get(kind, 0):
                    unmade.setdefault((kind, n), "")
    if not unmade:
        return text, []

    def words(match: re.Match) -> str:
        word, number = [g for g in match.groups() if g is not None]
        key = (_KIND[word.lower()], int(number))
        if key not in unmade:
            return match.group(0)
        return unmade[key] or ("the place" if key[0] == "Picture" else "the movement")

    fixes: list[str] = []
    if isinstance(data.get("style"), str):
        data["style"] = _TAG.sub(words, data["style"])
    for index, segment in enumerate(data["segments"]):
        if not isinstance(segment, dict):
            continue
        where = f"Segment {index + 1}" + (f" ({segment.get('title')})" if segment.get("title") else "")
        for field in ("prompt", "text", "description"):
            if isinstance(segment.get(field), str):
                segment[field] = _TAG.sub(words, segment[field])
        for name, kind in _LIST_FIELDS:
            chosen = segment.get(name)
            if not isinstance(chosen, list):
                continue
            gone = [n for n in chosen if isinstance(n, int) and (kind, n) in unmade]
            if gone:
                segment[name] = [n for n in chosen if n not in gone]
                fixes.append(f"{where}: {kind.lower()} {gone} only exists as a still to make; described in words instead.")
    return (json.dumps(data, ensure_ascii=False) if fixes else text), fixes


def repair_planned_script(text: str, available: dict[str, int]) -> tuple[str, list[str]]:
    """A planner's reply with its reference lists made to agree with its text and the connected references. The
    reply comes back untouched when nothing needed fixing; otherwise as JSON, keeping its shopping list of stills."""
    text, unmade = _without_unmade_references(text, available)
    script, fixes = drop_unavailable_references(parse_script(text), available)
    fixes = unmade + fixes
    script, added = add_mentioned_references(script, available)
    fixes += added
    if not fixes:
        return text, []
    data = _load_json(text.strip())
    to_make = data.get("references_to_make") if isinstance(data, dict) else None
    return script.to_json(fixes, to_make), fixes


#: H3's native structured prompts keep their visual body and sound in named fields.
_BODY_FIELD = re.compile(r"^(detailed_description|integrated_multimodal_description)[ \t]*:[ \t]*", re.MULTILINE)
_SOUND_FIELD = re.compile(r"^overall_soundscape[ \t]*:", re.MULTILINE)
_MUSIC_FIELD = re.compile(r"^non_diegetic_music[ \t]*:", re.MULTILINE)


def _with_style(style: str, prompt: str) -> str:
    """Prepend the style -- inside the description field of a structured H3 prompt, so the
    section layout (subject_definitions first) stays intact."""
    if not style:
        return prompt
    body = _BODY_FIELD.search(prompt)
    if body is None:
        return f"{style}\n\n{prompt}"
    head, rest = prompt[: body.end()], prompt[body.end() :]
    if rest.startswith("\n"):
        return f"{head}\n{style} {rest[1:]}"
    return f"{head}{style} {rest}"


def _add_note(prompt: str, note: str) -> str:
    """Append a note to the visual body: before overall_soundscape in a structured prompt."""
    sound = _SOUND_FIELD.search(prompt)
    if sound is None:
        return f"{prompt}\n\n{note}"
    return f"{prompt[: sound.start()].rstrip()} {note}\n\n{prompt[sound.start() :]}"


def without_music(prompt: str) -> str:
    """Switch off generated music: a music bed is mixed under the whole film instead.
    Structured prompts get ``non_diegetic_music: N/A``; plain prompts a closing line."""
    field = _MUSIC_FIELD.search(prompt)
    if field is None:
        return f"{prompt}\n\nMusic N/A: no background music or score of any kind."
    end = prompt.find("\n\n", field.end())
    return f"{prompt[: field.end()]} N/A{'' if end < 0 else prompt[end:]}"


def _join_tags(tags: list[str]) -> str:
    return tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]


# ------------------------------------------------------------------------- jobs


def build_jobs(
    script: Script,
    *,
    available: dict[str, int],
    video_has_audio: list[bool],
    default_seconds: float,
    continuity: str,
    base_seed: int,
    seed_mode: str = "increment",
    pose_instruction: str = DEFAULT_POSE_INSTRUCTION,
    mute_music: bool = False,
    first_frame: int = 0,
    last_frame: int = 0,
) -> list[Job]:
    """``first_frame`` / ``last_frame``: a connected picture the film starts / ends on exactly, for segments that
    do not name their own."""
    """Validate the whole script up front, so a long run never dies at segment 7."""
    if continuity not in CONTINUITY_FRAMES:
        raise ScriptError(f"continuity must be one of {', '.join(CONTINUITY_MODES)}.")

    jobs: list[Job] = []
    for index, segment in enumerate(script.segments):
        where = f"Segment {index + 1}" + (f" ({segment.title})" if segment.title else "")
        warnings: list[str] = []

        style = script.style.strip()
        text = _with_style(style, segment.prompt.strip())

        selected: dict[str, list[int]] = {}
        for kind, chosen in (
            ("Picture", segment.pictures),
            ("Video", segment.videos),
            ("Audio", segment.audios),
            ("Pose", segment.poses),
        ):
            count = available.get(kind, 0)
            if chosen is None:
                if kind == "Pose":
                    # Poses are moment-specific: send only the ones this segment names.
                    chosen = sorted({n for k, n in find_tags(text) if k == "Pose" and 1 <= n <= count})
                else:
                    chosen = list(range(1, count + 1))
            chosen = list(chosen)
            missing = [n for n in chosen if n > count]
            if missing:
                raise ScriptError(
                    f"{where} asks for {kind.lower()} {missing} but only {count} "
                    f"{kind.lower()}(s) are connected."
                )
            selected[kind] = chosen

        images = len(selected["Picture"]) + len(selected["Pose"])
        if images > MAX_IMAGES:
            raise ScriptError(
                f"{where} sends {len(selected['Picture'])} picture(s) and {len(selected['Pose'])} "
                f"pose(s); H3 takes at most {MAX_IMAGES} images per segment. List fewer with "
                f"'pictures:' or 'poses:'."
            )

        # H3 numbers audio labels across both kinds: each selected video's
        # soundtrack takes an <Audio j> first, then the standalone clips follow.
        # Poses are sent as pictures after the regular ones.
        soundtracks = sum(
            1 for n in selected["Video"] if n <= len(video_has_audio) and video_has_audio[n - 1]
        )
        picture_count = len(selected["Picture"])
        mapping = {
            "Picture": {n: ("Picture", slot + 1) for slot, n in enumerate(selected["Picture"])},
            "Pose": {n: ("Picture", picture_count + slot + 1) for slot, n in enumerate(selected["Pose"])},
            "Video": {n: ("Video", slot + 1) for slot, n in enumerate(selected["Video"])},
            "Audio": {n: ("Audio", soundtracks + slot + 1) for slot, n in enumerate(selected["Audio"])},
        }
        prompt = remap_tags(text, mapping, available, where)
        if selected["Pose"] and pose_instruction.strip():
            tags = [f"<Picture {mapping['Pose'][n][1]}>" for n in selected["Pose"]]
            prompt = _add_note(prompt, pose_instruction.strip().replace('{tags}', _join_tags(tags)))
        if mute_music:
            prompt = without_music(prompt)

        seconds = segment.duration if segment.duration is not None else float(default_seconds)
        cap = max_segment_seconds()
        if seconds > cap + 0.1:
            why = "H3's ~15s trained range" if cap >= 15 else f"the {cap:g}s segment cap (HAWK_MAX_SEGMENT_SECONDS)"
            warnings.append(f"{where}: {seconds:g}s is past {why}; clamped to {cap:g}s.")
            seconds = cap
        frames = frames_for_seconds(seconds)

        start = segment.first_frame or (first_frame if index == 0 else 0)
        end = segment.last_frame or (last_frame if index == len(script.segments) - 1 else 0)
        for name, number in (("first_frame", start), ("last_frame", end)):
            if number and number > available.get("Picture", 0):
                raise ScriptError(
                    f"{where}: {name} is picture {number} but only {available.get('Picture', 0)} "
                    f"picture(s) are connected."
                )

        mode = segment.continuity or continuity
        # A segment that starts on an exact picture is a cut: the previous tail would fight it for frame 0.
        tail = CONTINUITY_FRAMES[mode] if index > 0 and not start else 0
        if tail:
            limit = min(frames - 1, jobs[-1].frames)
            if tail > limit:
                smaller = sorted((n for n in CONTINUITY_FRAMES.values() if 0 < n <= limit), reverse=True)
                new_tail = smaller[0] if smaller else 0
                warnings.append(
                    f"{where}: a {tail}-frame continuity guide does not fit a {frames}-frame "
                    f"segment; using {new_tail}."
                )
                tail = new_tail

        seed = segment.seed if segment.seed is not None else base_seed + (index if seed_mode == "increment" else 0)

        files = sum(len(v) for v in selected.values()) + soundtracks
        if files > 12:
            warnings.append(f"{where}: {files} reference files; H3 is documented for at most 12.")
        if len(prompt) > 7000:
            warnings.append(f"{where}: prompt is {len(prompt)} characters; H3 is documented for 7000.")

        jobs.append(
            Job(
                index=index,
                title=segment.title,
                prompt=prompt,
                seconds=frames / FPS,
                frames=frames,
                pictures=selected["Picture"],
                videos=selected["Video"],
                audios=selected["Audio"],
                poses=selected["Pose"],
                seed=seed & 0xFFFFFFFFFFFFFFFF,
                tail_frames=tail,
                warnings=warnings,
                first_frame=start,
                last_frame=end,
            )
        )
    return jobs


def job_key(job: Job, context: dict, previous_key: str = "") -> str:
    """Hash of everything that shapes a segment. Chaining the previous key means a
    change to segment 2 also invalidates 3, 4... whose continuity guides it feeds."""
    payload = {k: v for k, v in asdict(job).items() if k != "warnings"}
    blob = json.dumps(
        {"job": payload, "context": context, "previous": previous_key},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

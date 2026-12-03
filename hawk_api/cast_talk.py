"""Group chats where every character is its own speaker ("Let them talk").

Each turn is one small model call for one character: its persona, its growth, its private feelings about the
user and the others, its own memory of older parts of the chat, and the recent conversation it could hear. No
tool catalogue: a character that wants something made asks for it ("make"), and the director (the full agent
with tools) makes it. Whispers: with whispers on, a user message starting with @Name is private to that
character, and so is the reply.
"""

from __future__ import annotations

import json
import re

MAX_FEELINGS = 6  # notes per relationship before they are condensed
MERGED_FEELINGS = 3
USER_KEY = "user"
TURN_WORDS = 60  # a spoken turn stays short, like a real conversation
STARVED_TURNS = 3  # passed over for longer than one rotation: this character speaks next, whoever was named
ACTS = ("selfie", "snap", "share", "group_shot")
MAX_SUBJECTS = 6  # Qwen Image 2.1 takes 16 references, so this is a coherence limit now, not an engine one

#: Split in two on purpose, and this is the whole reason why.
#:
#: A character turn used to be one prompt beginning "You are {name}", so two characters speaking in turn shared
#: no leading bytes at all and a provider's prompt cache could never match. Measured on the pod: group chats
#: cached at 21-55% where single-persona chats reached 88-91%, and the group chats are the expensive ones.
#:
#: These rules are identical for every character in a chat and for every turn, so they go first and stay warm.
#: The transcript follows (identical across characters too, unless a whisper was filtered out of it), and who
#: you are comes last, where it changes without invalidating anything above it. Reading the rules before the
#: identity costs nothing: the model is told who it is immediately before it has to answer, which is the most
#: salient position anyway.
CHARACTER_RULES_PROMPT = """You are one of the characters in a group chat. Stay fully in character as whoever the conversation below says you are.

HOW TO SPEAK
- It is your turn. Say one short turn (1-3 sentences, at most about {words} words) as your own character only: never write anyone else's lines.
- Talk to whoever the conversation calls for: usually the other characters. Address the user only when they spoke to you, asked something, or the moment really calls for it.
- React to what was just said, and move the conversation forward: every turn adds something new (an opinion, a question, a story, a tease, a disagreement, a decision). Never repeat or rephrase a point that was already made, by you or anyone else.
- Bring your own opinions, moods and quirks; tease, agree, argue or change the subject the way your character would.
- If the user asked you all something, work it out among yourselves (argue, compare, persuade) before anyone turns back to the user with an answer.
- Match the chat's language and style (Hinglish in Roman script if that is how it is going).
- A line in the form "(This happened, and is true from now on: ...)" is the scene, not something anyone said. Nobody is waiting for an answer to it: carry on from the situation it leaves you in, and never ask whether it happened or repeat it back.
- If you want an image or video made (a look to try, a photo of yourself, a scene), add "make" with a full description; the director makes it and everyone sees it. Only when it matters to the conversation. With "make", also say what kind it is and who is in it:
  "act": "selfie" (you take it, you are in it) | "snap" (you take it of someone else) | "share" (a picture you are showing) | "group_shot" (you take it, several of you are in it)
  "of": ["the names of whoever is in it"] -- your own name for a selfie.
- Add "pause": true only when the conversation has really run its course or cannot go on without the user; not just because someone could ask the user.{adaptive}

Reply with only JSON: {{"say": "...", "to": "<a name, user, or all>"{make_field}{grow_field}, "pause": false}}

{rules}"""

#: Everything that differs between one character and the next, sent below the conversation.
CHARACTER_SELF_PROMPT = """YOU ARE {name}
{persona}{growth}

WHO ELSE IS HERE
{others}
- The user: a real person in this chat.{listening}

YOUR PRIVATE FEELINGS (only you know these; the others can't see them unless you say them aloud)
{feelings}

YOUR MEMORY OF EARLIER IN THIS CHAT (your own point of view)
{memory}

It is your turn, {name}. Reply with the JSON only."""

ADAPTIVE_TURN = """
- You can change, gradually and believably. When a moment really shifts how you feel or who you are becoming, add "grow": [{{"about": "self" | "user" | "<a character's name>", "note": "one short sentence from your point of view"}}]. A note records a feeling, attitude, habit or preference, not an event. Good: "Feels Riya always steals the spotlight and pretends not to mind." Bad: "Talked about lehengas." Most turns need none.
- Your core identity never changes: name, age (always an adult), background and the platform rules."""

MEMORY_PROMPT = (
    "You are {name}. Write your own memory of the conversation below, from your point of view, for your future self. "
    "Keep: what happened and who said what that mattered to you, how you felt and feel about the user and each other "
    "character, promises, plans, jokes and running themes, and every asset id and link exactly. You only know what you "
    "heard; don't invent the others' thoughts. First person, plain text, at most 250 words."
)


def clean_feelings(feelings, limit: int = 12, chars: int = 240) -> dict[str, list[str]]:
    """{about: [notes]} with about "user" or a character id; short, no repeats, newest kept."""
    clean: dict[str, list[str]] = {}
    for about, notes in (feelings or {}).items() if isinstance(feelings, dict) else []:
        kept: list[str] = []
        for note in notes if isinstance(notes, list) else []:
            text = " ".join(str(note or "").split())[:chars]
            if text and text.lower() not in (n.lower() for n in kept):
                kept.append(text)
        if kept and str(about).strip():
            clean[str(about).strip()[:40]] = kept[-limit:]
    return clean


def visible_to(message: dict, member_id: str | None) -> bool:
    """Whispers are heard only by the character they were for (member_id None: the director, who hears all)."""
    private = message["content"].get("private_to") if isinstance(message.get("content"), dict) else None
    return not private or member_id is None or private == member_id


def reference_key(request: str, faces: list[tuple[str, str]], without: list[str]) -> str:
    """The picture's description with its references identified by name.

    Several references reach the engine as an ordered list and nothing labels them, so a prompt that says
    "the three of us on the terrace" leaves the model to guess which face belongs to which person -- and it
    guesses wrong, which is what a group shot of the wrong faces is. Naming them is the whole fix.

    A character with no avatar is named as having no reference rather than left out silently: the model can
    still draw her from the description, and the line says why that one likeness is not held.
    """
    lines = [request.strip()]
    if len(faces) > 1:
        lines.append(" ".join(f"<image{i}> is {name}." for i, (name, _) in enumerate(faces, 1))
                     + " Keep each face exactly as in her own reference.")
    elif faces:
        lines.append(f"Keep {faces[0][0]}'s face exactly as in the reference image.")
    if without:
        lines.append(f"There is no reference for {', '.join(without)}; draw "
                     + ("her" if len(without) == 1 else "them") + " from the description.")
    return "\n\n".join(line for line in lines if line)


def mentioned_all(text: str, names: list[str], exclude: int | None = None) -> list[int]:
    """Every character named in text (full name, a first name only they have, or @Name), in the order named.

    A first name shared by two characters names neither: "Riya" with a Riya Sharma and a Riya Kapoor in the
    room is not a reference to either of them, and guessing one is how a photo ends up owned by the wrong
    person. This is the one matcher; ownership and turn-taking both read it.
    """
    firsts = [name.split()[0].lower() if name else "" for name in names]
    found = []
    for index, name in enumerate(names):
        if index == exclude or not name:
            continue
        forms = [name]
        if len(firsts[index]) >= 3 and firsts.count(firsts[index]) == 1:
            forms.append(name.split()[0])  # "Sonia" for "Sonia Mausi"
        best = None
        for form in forms:
            match = re.search(rf"(?<![\w@])@?{re.escape(form)}\b", text or "", re.IGNORECASE)
            if match and (best is None or match.start() < best):
                best = match.start()
        if best is not None:
            found.append((best, index))
    return [index for _, index in sorted(found)]


def mentioned(text: str, cast: list[dict], names: list[str], exclude: int | None = None) -> int | None:
    """The first character named in text, other than exclude."""
    found = mentioned_all(text, names, exclude)
    return found[0] if found else None


def next_speaker(cast: list[dict], names: list[str], last_index: int | None, last_text: str, spoke: list[int]) -> int:
    """Who talks next: the character just named or asked; else whoever has waited longest (never the same twice).
    Naming yields to anyone passed over for more than a rotation, so two characters who keep naming each other
    can't leave a third out of the conversation. The character the user plays ("me") never takes a turn."""
    voiced = [i for i in range(len(cast)) if not cast[i].get("me")] or [0]
    order = [i for i in voiced if i != last_index] or voiced
    waited = {i: (len(spoke) - 1 - max((n for n, s in enumerate(spoke) if s == i), default=-10_000)) for i in order}
    starved = [i for i in order if waited[i] >= max(STARVED_TURNS, len(cast))]  # never spoken counts as starved
    named = mentioned(last_text, cast, names, exclude=last_index)
    if named is not None and named not in order:
        named = None  # naming the user's character asks the user, not a turn for the model
    if named is not None and (not starved or named in starved):
        return named
    return max(starved or order, key=lambda i: (waited[i], -i))


def parse_turn(text: str) -> dict | None:
    """A character's turn: {"say", "to", "make"?, "act"?, "of"?, "grow"?, "pause"?}."""
    text = (text or "").strip()
    fenced = re.match(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    for candidate in (text, text[start : end + 1] if 0 <= start < end else ""):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("say"), str) or not data["say"].strip():
            continue
        turn = {"say": data["say"].strip(), "to": str(data.get("to") or "").strip()[:40]}
        if isinstance(data.get("make"), str) and data["make"].strip():
            turn["make"] = data["make"].strip()[:1500]
            # Only beside a make: an act with nothing to make is noise. A model that ignores both
            # fields produces exactly the turn it did before they existed.
            act = str(data.get("act") or "").strip().lower().replace("-", "_").replace(" ", "_")
            if act in ACTS:
                turn["act"] = act
            raw = data.get("of")
            wanted = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
            of = [str(n).strip()[:40] for n in wanted if isinstance(n, str) and str(n).strip()]
            if of:
                turn["of"] = of[:MAX_SUBJECTS]
        grow = []
        for item in data.get("grow") if isinstance(data.get("grow"), list) else []:
            if isinstance(item, dict) and isinstance(item.get("note"), str) and item["note"].strip():
                grow.append({"about": str(item.get("about") or "self").strip()[:40], "note": item["note"].strip()[:240]})
        if grow:
            turn["grow"] = grow[:3]
        if data.get("pause"):
            turn["pause"] = True
        return turn
    return None


def spoken_anyway(text: str, names=()) -> dict | None:
    """A last resort for a model that would not answer with JSON: read the reply as plain speech.

    ``make``, ``act``, ``grow`` and ``pause`` are optional by design, so a turn built from prose alone is a
    duller turn rather than a broken one -- and the alternative, a character that says nothing at all, is
    indistinguishable from the chat being broken. A prose model is chosen for its voice, not its formatting,
    so this exists for it; callers should reach here only once the strict attempts are spent, because the
    retry that asks again for JSON usually gets ``make`` and ``grow`` back too.

    A reply that *tried* to be JSON is treated differently: raw braces read terribly as dialogue, so only an
    intact ``say`` value is salvaged out of it and a mangled object with nothing quotable stays a failure.
    """
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        hit = re.search(r'"say"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if not hit:
            return None
        try:
            text = json.loads(f'"{hit.group(1)}"').strip()
        except json.JSONDecodeError:
            return None
    else:
        fenced = re.match(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
    # "Nisha: chal na" -- the shape split_spoken_lines already recovers. Stripped only when it is one of the
    # cast's actual names, not "any capitalised word before a colon": guessing there silently eats the opening
    # of a line like "Listen to me: I said no".
    pattern = "|".join(re.escape(name) for name in names if name)
    if pattern:
        text = re.sub(rf"^[ \t*_]{{0,4}}(?:{pattern})[ \t]*[:—-][ \t]*", "", text, count=1, flags=re.IGNORECASE)
    text = text.strip()
    return {"say": text, "to": ""} if text else None

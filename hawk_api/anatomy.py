"""Fixed anatomy rules added to every video segment before it renders.

H3 sometimes draws a nude man with a smooth, empty groin. Every segment that shows a man undressed (or in a sex
scene, which implies it) gets one sentence asking for his erect penis, whatever wrote the script: the planner,
Studio's script box, render_film, a storyboard film. The writer's text is kept as written; the sentence goes at
the end of the shot description, ahead of the sound sections of a six-section H3 prompt.
"""

from __future__ import annotations

import json
import re

from .pose_guide import _SEGMENT_BREAK

NUDE_MAN_RULE = ("Every nude man in this shot has his own erect penis, attached at his groin with one scrotum "
                 "beneath it, visible whenever his groin is in frame; never a smooth or missing groin.")

_MAN = re.compile(r"\b(man|men|male|males|guy|guys|boyfriend|husband|he|him|his|himself)\b", re.I)
# Topless / bare-chested are left out: a man shown bare above the waist has no groin in question.
# Undress words say someone is bare but not who; sex words imply the man is too.
_UNDRESS_WORDS = r"nude|naked|nudity|undress\w*|unclothed|strips?|stripped"
_SEX_WORDS = (r"sex|sexual|penetrat\w*|\w*fuck\w*|blowjob|fellatio|handjob|cunnilingus|oral sex|thrust\w*|"
              r"penis|cock|dick|erection|erect|cum\w*|ejaculat\w*|doggy\w*|missionary|cowgirl")
_NUDE_WORDS = rf"{_UNDRESS_WORDS}|{_SEX_WORDS}"
_NUDE = re.compile(rf"\b({_NUDE_WORDS})\b", re.I)
# A nude word that is denied ("never undresses", "no male nudity", "not naked") says the man stays clothed.
_DENIED = re.compile(rf"\b(?:no|not|never|without|nor)\b(?:\s+\w+){{0,3}}?\s+(?:{_NUDE_WORDS})\b", re.I)
_SEX = re.compile(rf"\b({_SEX_WORDS})\b", re.I)
# A sentence that names a woman first, with no "both/they": the undress word is hers, as in "she rolls over, fully nude, smiling at him".
_WOMAN = re.compile(r"\b(she|her|hers|herself|woman|women|girl|girls|wife|lady)\b", re.I)
_BOTH = re.compile(r"\b(both|they|them|each other|together|everyone|all of them)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?;:])\s+|\n+")
# Where the sound sections of a six-section H3 prompt begin; the rule goes in front of them.
_SOUND = re.compile(r"\n\s*overall_soundscape\s*:", re.I)


def _shows_nude_man(text: str) -> bool:
    """True when one sentence puts a man together with nudity or sex.

    Checked sentence by sentence, so "she is naked ... he holds the phone" in different sentences, or a clothed
    photographer next to a nude woman, does not count; denied nudity ("he never undresses") is ignored. An undress word
    in a sentence that names a woman first ("she turns over, fully nude, looking at him") is hers: only a sex word, or
    "both"/"they", makes it his too.
    """
    for sentence in _SENTENCE.split(text):
        if not _MAN.search(sentence):
            continue
        said = _DENIED.sub(" ", sentence)
        if _SEX.search(said):
            return True
        if _NUDE.search(said):
            woman, man = _WOMAN.search(said), _MAN.search(said)
            # the sentence is about whoever is named first: "he undresses by her" is his, "she strips for him" hers
            if not woman or man.start() < woman.start() or _BOTH.search(said):
                return True
    return False


def needs_rule(text: str) -> bool:
    return bool(text) and NUDE_MAN_RULE not in text and _shows_nude_man(text)


def add_rule(text: str) -> str:
    """One segment's prompt with the nude-man rule added, or unchanged when it shows no nude man."""
    if not needs_rule(text):
        return text
    sound = _SOUND.search(text)
    if sound:
        head = text[:sound.start()].rstrip()
        return f"{head} {NUDE_MAN_RULE}{text[sound.start():]}"
    return f"{text.rstrip()} {NUDE_MAN_RULE}"


def apply(script: str | None) -> str | None:
    """The whole script with the rule added to each segment that needs it.

    A JSON script (the planner's format, or a script object from the API) has it added to each segment's prompt;
    plain text is split on its ``---`` separators like any hand-written script.
    """
    if not script:
        return script
    try:
        data = json.loads(script)
    except (TypeError, ValueError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("segments"), list):
        changed = False
        for segment in data["segments"]:
            if isinstance(segment, dict) and isinstance(segment.get("prompt"), str):
                new = add_rule(segment["prompt"])
                if new != segment["prompt"]:
                    segment["prompt"], changed = new, True
        return json.dumps(data) if changed else script
    blocks = _SEGMENT_BREAK.split(script)
    for index, block in enumerate(blocks):
        if index % 2 == 0 and block.strip():  # the separators sit at the odd indices
            blocks[index] = add_rule(block.rstrip("\n")) + block[len(block.rstrip("\n")):]
    return "".join(blocks)

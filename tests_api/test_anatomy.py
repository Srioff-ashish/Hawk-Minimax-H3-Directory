import json
import unittest

from hawk_api import anatomy
from hawk_api.anatomy import NUDE_MAN_RULE


SIX = ("subject_definitions:\n<Subject 1> is Neeta.\n<Subject 2> is a nude man.\n\nsummary:\nx\n\n"
       "detailed_description:\n[Shot 1] He kneels behind her, penetrating her.\n\n"
       "overall_soundscape: moans.\n\nnon_diegetic_music: N/A")


class AnatomyRuleTests(unittest.TestCase):

    def test_nude_man_segment_gets_the_rule_before_the_sound_sections(self):
        out = anatomy.add_rule(SIX)
        assert NUDE_MAN_RULE in out
        assert out.index(NUDE_MAN_RULE) < out.index("overall_soundscape")
        assert out.endswith("non_diegetic_music: N/A")

    def test_plain_segment_gets_the_rule_at_the_end(self):
        assert anatomy.add_rule("A naked man stands by the window.").endswith(NUDE_MAN_RULE)

    def test_scenes_without_a_nude_man_are_left_alone(self):
        for text in ("She undresses slowly in the mirror, fully nude.",          # a woman alone
                     "A man in a suit walks down the street.",                   # a clothed man
                     ""):
            assert anatomy.add_rule(text) == text

    def test_clothed_man_beside_a_nude_woman_is_left_alone(self):
        # The rooftop shoot that drew a penis on the woman: a clothed photographer, a topless woman.
        text = ("<Subject 2> is a young adult man, the photographer, seen only from behind: black t-shirt, "
                "dark jeans. Only his back is visible; he stays fully clothed and never undresses.\n"
                "She unties the knot and stretches the ends apart until her breasts are fully bare. "
                "She is nude from the waist up. <Subject 2> only nudges his phone.\n"
                "The only nudity is her bare breasts; no male nudity anywhere, he is not naked.")
        assert anatomy.add_rule(text) == text

    def test_man_and_sex_in_one_sentence_still_counts(self):
        for text in ("She rides him slowly, penetrating herself on him.",
                     "He thrusts into her from behind.",
                     "<Subject 2> is a nude man."):
            assert NUDE_MAN_RULE in anatomy.add_rule(text), text

    def test_nude_woman_looking_at_a_clothed_man_is_left_alone(self):
        # Aboli's spa video (job 3ba2dbb2): the rule fired on her turn-over and drew a penis on her.
        for text in ("She slowly rolls onto her back on the table, fully nude and glistening, and looks up at him "
                     "with a wicked smile, inviting him.",
                     "She undresses in front of him, smirking."):
            assert anatomy.add_rule(text) == text, text

    def test_both_naked_or_a_naked_man_still_counts(self):
        for text in ("She and the man are both naked on the bed.",
                     "He undresses and stands by her.",
                     "She strokes his erect penis."):
            assert NUDE_MAN_RULE in anatomy.add_rule(text), text

    def test_rule_is_added_once(self):
        once = anatomy.add_rule(SIX)
        assert anatomy.add_rule(once) == once
        assert anatomy.apply(anatomy.apply(SIX)).count(NUDE_MAN_RULE) == 1

    def test_json_script_each_segment(self):
        script = json.dumps({"title": "t", "segments": [
            {"prompt": "She smiles at the camera, clothed."},
            {"prompt": SIX},
        ]})
        data = json.loads(anatomy.apply(script))
        assert NUDE_MAN_RULE not in data["segments"][0]["prompt"]
        assert NUDE_MAN_RULE in data["segments"][1]["prompt"]

    def test_text_script_split_on_separators(self):
        script = "She waves hello.\n---\nHe is naked on the bed with her, thrusting.\n"
        out = anatomy.apply(script)
        first, second = out.split("---")
        assert NUDE_MAN_RULE not in first
        assert NUDE_MAN_RULE in second
        assert out.endswith("\n")

    def test_none_and_empty_pass_through(self):
        self.assertIsNone(anatomy.apply(None))
        assert anatomy.apply("") == ""


if __name__ == "__main__":
    unittest.main()

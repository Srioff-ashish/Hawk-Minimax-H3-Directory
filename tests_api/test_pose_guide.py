"""The sex-position guide: every entry complete, names matched the way briefs write them."""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api import pose_guide  # noqa: E402

FIELDS = ("tags:", "her:", "him:", "hands:", "faces:", "camera:", "motion:", "watch:", "prompt:")


class PoseGuide(unittest.TestCase):
    def test_every_position_carries_every_field(self):
        rules, poses = pose_guide.load()
        self.assertIn("know no position names", rules)
        self.assertIn("the man is out of frame", rules)
        self.assertGreaterEqual(len(poses), 20)
        for pose in poses:
            for field in FIELDS:
                self.assertIn(field, pose.text, f"{pose.key} lacks {field}")
        self.assertEqual(len({p.key for p in poses}), len(poses), "keys are unique")

    def test_the_longest_name_wins(self):
        keys = lambda text: [p.key for p in pose_guide.mentioned(text)]
        self.assertEqual(keys("Standing Full Nelson Anal"), ["full-nelson-standing"])
        self.assertEqual(keys("lying full nelson"), ["full-nelson-lying"])
        self.assertEqual(keys("reverse cowgirl, then doggy"), ["doggy", "reverse-cowgirl"])
        self.assertEqual(keys("a walk on the beach"), [])

    def test_lookup_lists_matches_or_the_index(self):
        self.assertEqual({p["key"] for p in pose_guide.lookup("nelson")["positions"]},
                         {"full-nelson-lying", "full-nelson-standing"})
        self.assertIn("note", pose_guide.lookup(None))
        self.assertIn("error", pose_guide.lookup("a sunset walk"))

    def test_the_planner_gets_the_guide_only_for_a_sexual_brief(self):
        self.assertEqual(pose_guide.planner_note("A walk in the park at golden hour"), "")
        named = pose_guide.planner_note("Wall lift in the shower")
        self.assertIn("Standing carry / Wall lift", named)
        self.assertNotIn("Butterfly", named)
        unnamed = pose_guide.planner_note("They have sex on the sofa")
        self.assertIn("Doggy style", unnamed, "no position named: the core ones in full to choose from")
        self.assertIn("Butterfly", unnamed, "and the rest by name")
        self.assertLess(len(unnamed), 13500, "but not every entry in full")

    def test_a_lookup_by_name_finds_exactly_that_position(self):
        # The tool is asked for a position, so everyday names count there and the loose word search is not needed.
        for query, key in (("missionary", "missionary"), ("69", "sixty-nine"), ("leap frog", "leap-frog"),
                           ("lotus", "lotus"), ("wheelbarrow", "wheelbarrow"), ("candle", "candle"),
                           ("full nelson", "full-nelson-standing"), ("bullseye", "bullseye")):
            self.assertEqual([p["key"] for p in pose_guide.lookup(query)["positions"]], [key], query)

    def test_an_image_prompt_gets_the_geometry_of_the_position_it_names(self):
        note = pose_guide.image_note("Explicit photo of a couple in the mating press, hotel room")
        self.assertIn("Mating press:", note)
        self.assertIn("Camera:", note)
        self.assertEqual(pose_guide.image_note("A woman with a butterfly tattoo at a candle-lit dinner"), "")
        sentence = pose_guide.lookup("mating press")["positions"][0]["guide"].split("prompt: ")[1]
        self.assertEqual(pose_guide.image_note(f"Mating press. {sentence}"), "", "not repeated when already written out")

    def test_an_oral_scene_written_without_a_position_name_gets_its_entry(self):
        # Live: a chat's shots said "kneeling", "cock" and "deepthroat" but named no position, so the planner got no
        # guide at all and the oral segments came out as guesses.
        shots = ("Close-up of Neeta kneeling on a bed, mouth wide open. Sam's 10-inch cock thrusts deep into her mouth. "
                 "A series of brutal, fast deepthroat thrusts, saliva at her chin.")
        self.assertIn("POV deepthroat", pose_guide.planner_note(shots))
        self.assertEqual([p.key for p in pose_guide.mentioned("she sucks his cock on her knees")], ["kneeling-blowjob"])
        self.assertEqual([p.key for p in pose_guide.mentioned("a sofa blowjob from the side")], ["sofa-side-blowjob"])
        self.assertEqual(pose_guide.planner_note("a cherry in her mouth"), "")

    def test_everyday_words_are_not_positions(self):
        for brief in ("She has a pink butterfly tattoo on her thigh", "A candle-lit dinner on the terrace",
                      "A cowgirl at a rodeo", "He walks the doggy in the park", "The wrestler hits a piledriver",
                      "Dick Grayson patrols Gotham", "The rooster's cock crows", "Route 69", "A pretzel stand", "Hit the bullseye",
                      "She watches Northern Exposure", "He draws the king of clubs", "A ham sandwich", "A wishbone at dinner"):
            self.assertEqual(pose_guide.planner_note(brief), "", brief)

    def test_in_a_sexual_brief_they_count_unless_they_name_a_thing(self):
        keys = lambda text: [p.key for p in pose_guide.mentioned(text)]
        self.assertEqual(keys("they have sex, candle position"), ["candle"])
        self.assertEqual(keys("prone bone in a candle-lit room"), ["prone-bone"])
        self.assertEqual(keys("sex, her butterfly tattoo showing, doggy"), ["doggy"])
        self.assertEqual(keys("mating press then piledriver"), ["mating-press", "piledriver"],
                         "a name nothing else means makes the brief sexual")

    def test_the_new_positions_are_found_by_the_names_people_use(self):
        keys = lambda text: [p.key for p in pose_guide.mentioned(text)]
        for brief, key in (("standing congress", "standing-face-to-face"), ("upstanding citizen, sex", "wall-lift"),
                           ("elevated missionary", "missionary-pillow"), ("sex in the bellarina", "ballerina"),
                           ("lotus face to face, sex", "lotus"), ("Seated Wheelbarrow", "seated-wheelbarrow"),
                           ("cowgirl helper", "cowgirls-helper"), ("rider on fire", "rider-on-fire"),
                           ("69, oral sex", "sixty-nine"), ("Face-Sitting", "face-sitting"),
                           ("Butter Churner", "butter-churner"), ("Stand And Deliver, sex", "stand-and-deliver"),
                           ("standing rear entry", "standing-doggy"), ("straddle on all four", "straddle-all-fours"),
                           ("bullseye, oral sex", "bullseye"), ("DP Cowgirl", "dp-cowgirl"),
                           ("Doggy Double Penetration", "dp-doggy"), ("Missionary Double, threesome", "dp-missionary"),
                           ("Reverse Right Angle, double penetration", "dp-reverse-right-angle"),
                           ("Piledriver DP", "dp-piledriver"), ("spooning dp", "dp-spooning")):
            self.assertEqual(keys(brief), [key], brief)


    def test_a_hand_written_script_gets_the_geometry_per_segment(self):
        script = ("duration: 10\nRebel and two men, doggy DP on the bed, his penis in her vagina\n---\n"
                  "duration: 10\nRebel sips wine on the terrace\n")
        out = pose_guide.script_note(script)
        first, second = out.split("\n---\n")
        self.assertIn("crouches over her from behind", first)
        self.assertIn("Motion:", first)
        self.assertNotIn("Position geometry", second, "a story segment is left alone")
        self.assertTrue(first.startswith("duration: 10\nRebel and two men"), "the writer's text is kept")
        self.assertEqual(pose_guide.script_note(out), out, "added once")

    def test_the_picker_index_lists_every_position_with_a_group_and_a_badge(self):
        out = pose_guide.index()
        _, poses = pose_guide.load()
        self.assertEqual(out["total"], len(poses))
        self.assertEqual([row["key"] for row in out["positions"]], [p.key for p in poses])
        for row in out["positions"]:
            self.assertIn(row["group"], out["groups"], row["key"])
            self.assertIn(row["status"], ("good", "partial", "bad", "untested"), row["key"])
        self.assertTrue(all(any(r["group"] == g for r in out["positions"]) for g in out["groups"]),
                        "an empty group is not offered as a tab")
        self.assertEqual(next(r for r in out["positions"] if r["key"] == "dp-doggy")["group"], "Two men")

    def test_the_picker_search_finds_by_name_alias_or_part(self):
        keys = lambda q: [row["key"] for row in pose_guide.index(q)["positions"]]
        self.assertEqual(keys("spit roast"), ["spitroast-edge", "spitroast-lying-three"])
        self.assertEqual(keys("nelson"), ["full-nelson-lying", "full-nelson-standing"])
        self.assertIn("dp-doggy", keys("doggy"))
        self.assertEqual(keys("no such position at all"), [])
        self.assertEqual(keys("kneeling blowjob")[0], "kneeling-blowjob", "its own name first, before a tag match")

    def test_every_badge_names_a_real_position_and_never_reaches_a_prompt(self):
        with open(pose_guide.STATUS_PATH, encoding="utf-8") as handle:
            recorded = json.load(handle)["positions"]
        _, poses = pose_guide.load()
        known = {p.key for p in poses}
        self.assertFalse(set(recorded) - known, "a badge for a position the guide does not have")
        for key, result in recorded.items():
            self.assertIn(result["beta5"], ("good", "partial", "bad"), key)
        note = pose_guide.planner_note("sex scene: mating press then doggy")
        self.assertNotIn("second woman (beta5", note, "badges are for the picker only")

    def test_one_entry_in_full_for_the_detail_view(self):
        found = pose_guide.entry("spitroast-edge")
        self.assertEqual(found["group"], "Two men")
        self.assertTrue(found["fields"]["camera"].startswith("Three-quarter view"))
        self.assertIsNone(pose_guide.entry("not-a-position"))

    def test_lying_positions_ask_for_a_wide_frame(self):
        self.assertEqual(pose_guide.entry("prone-bone")["frame"], "16:9")
        self.assertEqual(pose_guide.entry("cowgirl")["frame"], "", "her-on-top keeps the default frame")
        rows = {row["key"]: row for row in pose_guide.index()["positions"]}
        self.assertEqual(rows["seashell"]["frame"], "16:9")
        rules, _ = pose_guide.load()
        self.assertIn("16:9", rules, "the shared rules tell the agent and planner about frame shape")


if __name__ == "__main__":
    unittest.main()

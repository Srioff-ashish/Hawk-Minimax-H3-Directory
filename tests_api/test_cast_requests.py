"""Asking a character to add someone to the chat adds them (shaped on a live chat where "include her in chat
group" was answered in voice, saved to memory as done, and a later set_persona overwrote the lead)."""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api.agent import asks_cast_change, asks_to_make, is_chat_mechanics, named_engine, tidy_canon  # noqa: E402
from test_agent import AgentHarness, tiny_png  # noqa: E402

PROSE = "deepseek-ai/deepseek-v4.1-flash"
DIRECTOR = "xai/grok-4.6"


class Detect(unittest.TestCase):
    def test_cast_requests(self):
        for text in ("i fuck her for 60 min ..include her i chat group", "creaye persona ,add character ,set persona",
                     "set avataar correctly", "rebel avaaar theek kar apna", "add Priya to the chat",
                     "usko group mein daal do", "remove Sakshi from the chat", "2310bb217002 is rebel avatar..correct it",
                     "change you name in chat Anjali", "update persoa", "update your ame in persona Anal",
                     "rename Mrs Khanna to Anjali"):
            with self.subTest(text=text):
                self.assertTrue(asks_cast_change(text))
        for text in ("next day .i wake up", "tu bata teri hawas khatam hui", "bring me tea", "toh kitne lekar aayi",
                     "Mrs khanna what is your first name??"):
            with self.subTest(text=text):
                self.assertFalse(asks_cast_change(text))

    def test_make_requests_start_on_the_director(self):
        # The prose model answers these in character and never calls the tool ("make video" got two paragraphs).
        for text in ("make video", "plan_render video", "pla_render video", "video banane de is poori scene ka",
                     "ek pic bhej", "create a video of us", "render it", "selfie bhejo", "photo khinch le meri",
                     "make a picture of Neeta at the pool", "is scene ka video bana",
                     # Typed fast on a phone, from live chats that had to ask two or three times.
                     "she is still in harness and blindfold..keira video baa", "give me the ic and video",
                     "did you guys took ay pictures..show me", "vdo bana", "keira video bna de", "video kar"):
            with self.subTest(text=text):
                self.assertTrue(asks_to_make(text))
        for text in ("next day .i wake up", "tu bata teri hawas khatam hui", "bring me tea",
                     "did you like the video?", "mai zara washroom se aata hoon", "make me some chai",
                     "video bas itna tha", "that scene was hot", "show me your face"):
            with self.subTest(text=text):
                self.assertFalse(asks_to_make(text))

    def test_chat_mechanics_are_not_memory(self):
        for text in ("Mrs. Khanna has now been added to the chat group.", "Her avatar asset is 25309665bef5.",
                     "Her name in chat is now Anal, replacing Anjali.",
                     "Her avatar is now created and set in the group alongside Rebel's and Sakshi's avatars.",
                     "Her avatar is the image the user attached in chat.", "Her image in the group picture is 2e8f250a35d0.",
                     "Her real, unedited face is now her profile photo in the mohalla group."):
            with self.subTest(text=text):
                self.assertTrue(is_chat_mechanics(text))
        for text in ("Must bring Mrs. Khanna to the master's bed.", "Calls the user boss.",
                     "Rebel's best friend Sakshi lives next door.", "Her chinal colour is Royal Cobalt.",
                     "Every morning at 7 she sends a selfie.", "Was born in 1980 in Ludhiana."):
            with self.subTest(text=text):
                self.assertFalse(is_chat_mechanics(text))
        kept, _, _ = tidy_canon([{"text": "Mrs. Khanna has now been added to the chat group.", "kind": "fact"},
                                 {"text": "Calls the user boss.", "kind": "rule"}])
        self.assertEqual([k["text"] for k in kept], ["Calls the user boss."])


class Engines(unittest.TestCase):
    def test_named_engines(self):
        for text, engine in (("Use engine krea2.", "krea2"), ("with engine krea2", "krea2"), ("use Krea 2 for it", "krea2"),
                             ("Same scene. Use engine zimage.", "zimage"), ("z-image se banao", "zimage"),
                             ("Use engine seedream.", "seedream"), ("seedream flash please", "seedream-flash"),
                             ("engine: turbo", "turbo"), ("try qwen 2.1", "qwen21"), ("make it on ph3", "ph3")):
            with self.subTest(text=text):
                self.assertEqual(named_engine(text), engine)
        for text in ("make the best photo", "a fast one", "local market at night", "turbo base video", "next morning"):
            with self.subTest(text=text):
                self.assertEqual(named_engine(text), "")


class InTheChat(AgentHarness):
    async def test_a_new_name_joins_and_the_lead_stays(self):
        def reply(body):
            if not any(m["role"] == "assistant" for m in body["messages"]):
                return json.dumps({"say": "Aao Khanna ji.", "actions": [
                    {"tool": "set_persona", "args": {"name": "Mrs. Khanna", "persona": "A neighbour."}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}, {"name": "Sakshi", "persona": "Sakshi."}],
            "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "include her in the chat group"})
        view = await self.settle(chat)
        self.assertEqual([m["display_name"] for m in view["session"]["cast"]], ["Rebel", "Sakshi", "Mrs. Khanna"])
        self.assertEqual(view["session"]["cast"][0]["persona"], "Rebel.", "the lead was not overwritten")
        first = next(r for r in self.atlas.requests if str(r["messages"][0]["content"]).startswith("You are Hawk"))
        self.assertEqual(first["model"], DIRECTOR, "a cast change goes to the model that calls tools")

    async def test_ordinary_talk_still_uses_the_prose_model(self):
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}], "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "next day, i wake up"})
        await self.settle(chat)
        first = next(r for r in self.atlas.requests if str(r["messages"][0]["content"]).startswith("You are Hawk"))
        self.assertEqual(first["model"], PROSE)

    async def test_a_make_request_answered_with_talk_is_asked_again(self):
        # Live: "keira video bana" got a paragraph about the video and nothing made, until the third ask.
        def reply(body):
            text = json.dumps(body["messages"])
            if "only talked about it" in text:
                return json.dumps({"say": "Le, ban raha hai.", "actions": [
                    {"tool": "list_library", "args": {}}], "done": False})
            if any(m["role"] == "tool" for m in body["messages"]) or "list_library" in text:
                return json.dumps({"say": "Ho gaya.", "actions": [], "done": True})
            return json.dumps({"say": "Main abhi video banati hoon, ekdum cinematic...", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}], "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "rebel video baa"})
        await self.settle(chat)
        messages = self.agent.store.messages(chat)
        said = [m["content"].get("say") for m in messages if m["role"] == "assistant"]
        self.assertNotIn("Main abhi video banati hoon, ekdum cinematic...", said, "the talk-only answer is not kept")
        self.assertEqual(said[0], "Le, ban raha hai.")
        self.assertTrue(any(m["role"] == "tool" for m in messages), "the second answer acted")

    async def test_a_make_request_is_asked_again_only_once(self):
        self.atlas.reply = lambda body: json.dumps({"say": "Nahi, yeh main nahi banaungi.", "actions": [], "done": True})
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}], "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "make video"})
        await self.settle(chat)
        messages = self.agent.store.messages(chat)
        self.assertEqual([m["content"].get("say") for m in messages if m["role"] == "assistant"],
                         ["Nahi, yeh main nahi banaungi."], "a refusal stands after one retry")
        self.assertEqual(sum(1 for m in messages if m["content"].get("kind") == "repair"), 1)

    async def test_a_video_gets_the_position_the_user_named(self):
        # Live: "Lying full nelson position for neeta", then "make video"; the shots said "pinned, arms locked" and
        # never the name, so the pose guide never reached the planner.
        def reply(body):
            if any(m["role"] == "tool" for m in body["messages"]) or "make_video" in json.dumps(body["messages"][1:]):
                return json.dumps({"say": "Ho gaya.", "actions": [], "done": True})
            return json.dumps({"say": "Le.", "actions": [{"tool": "make_video", "args": {
                "identity_asset_ids": [], "character": "Rebel.", "shots": ["He fucks her, pinned helpless."]}}]})

        self.atlas.reply = reply
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}], "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        self.agent.store.add_message(chat, "user", {"text": "Lying full nelson position for her"})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "make video"})
        await self.settle(chat)
        call = next(m["content"] for m in self.agent.store.messages(chat)
                    if m["role"] == "tool" and m["content"].get("tool") == "make_video")
        self.assertIn("Position for the sex shots: Lying full nelson.", call["args"]["setting"])

    async def test_a_picture_that_names_its_position_keeps_it(self):
        args = {"prompt": "they have sex, doggy style on the bed"}
        chat = (await self.http.post("/v1/agent/sessions", json={
            "cast": [{"name": "Rebel", "persona": "Rebel."}], "prose_model": PROSE, "model": DIRECTOR})).json()["id"]
        self.agent.store.add_message(chat, "user", {"text": "Lying full nelson position for her"})
        self.assertEqual(self.agent._with_position(chat, "generate_image", args), args)
        plain = {"prompt": "Rebel at the beach at sunset"}
        self.agent.store.add_message(chat, "user", {"text": "now missionary"})
        self.assertEqual(self.agent._with_position(chat, "generate_image", plain), plain,
                         "an everyday word does not reach a picture that is not a sex scene")

    async def test_editing_the_cast_without_an_avatar_keeps_it(self):
        chat = await self.new_chat(cast=[{"name": "Rebel", "persona": "Rebel."}])
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]
        rebel = view["cast"][0]["id"]
        uploaded = await self.http.post("/v1/assets", files={"files": ("face.png", tiny_png(), "image/png")})
        self.agent_avatar = uploaded.json()["assets"][0]["id"]
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": rebel, "name": "Rebel", "persona": "Rebel.", "avatar_asset_id": self.agent_avatar}]})
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": rebel, "name": "Rebel", "persona": "Rebel."}, {"name": "Sakshi", "persona": "S."}]})
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]
        self.assertEqual(view["cast"][0]["avatar_asset_id"], self.agent_avatar)
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": rebel, "name": "Rebel", "persona": "Rebel.", "avatar_asset_id": ""}]})
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]
        self.assertEqual(view["cast"][0]["avatar_asset_id"], "", "an empty id still removes it")

    async def test_pictures_without_an_owner_do_not_land_on_the_lead(self):
        uploaded = await self.http.post("/v1/assets", files={"files": ("face.png", tiny_png(), "image/png")})
        meu_face = uploaded.json()["assets"][0]["id"]
        calls = iter([[{"tool": "set_references", "args": {"asset_ids": [meu_face]}}],
                      [{"tool": "set_references", "args": {"asset_ids": [meu_face], "speaker": "Meu"}}]])

        def reply(body):
            actions = next(calls, [])
            return json.dumps({"say": "Ok.", "actions": actions, "done": not actions})

        self.atlas.reply = reply
        chat = await self.new_chat(cast=[{"name": "Randitya", "persona": "R."}, {"name": "Meu", "persona": "M."}])
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "set the reference pictures"})
        view = await self.settle(chat)
        cast = {m["display_name"]: m for m in view["session"]["cast"]}
        self.assertEqual(cast["Randitya"].get("refs") or [], [], "the lead keeps his own pictures")
        self.assertEqual(cast["Meu"]["refs"], [meu_face])
        errors = [m["content"].get("error") for m in view["messages"] if m["role"] == "tool"]
        self.assertIn("pass speaker", errors[0])

    async def test_a_renamed_character_keeps_their_former_names(self):
        chat = await self.new_chat(cast=[{"name": "Rebel", "persona": "R."}, {"name": "Mrs. Khanna", "persona": "K."}])
        khanna = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]["cast"][1]["id"]
        for new in ("Anjali", "Anal"):
            await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
                {"id": "main", "name": "Rebel", "persona": "R."}, {"id": khanna, "name": new, "persona": "K."}]})
        member = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]["cast"][1]
        self.assertEqual(member["display_name"], "Anal")
        self.assertEqual(member["aka"], ["Mrs. Khanna", "Anjali"], "her old lines still find her face")
        from hawk_api.agent import find_member
        self.assertEqual(find_member([{"name": "Rebel"}, member], "Mrs. Khanna"), 1)

    async def test_a_named_engine_is_the_one_that_runs(self):
        calls = iter([[{"tool": "generate_image", "args": {"prompt": "a street at night", "engine": "auto"}}]])

        def reply(body):
            actions = next(calls, [])
            return json.dumps({"say": "Ok.", "actions": actions, "done": not actions})

        self.atlas.reply = reply
        chat = await self.new_chat(persona="You are Tara.", name="Tara")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "A street at night. Use engine zimage."})
        view = await self.settle(chat)
        tool = next(m["content"] for m in view["messages"] if m["role"] == "tool" and m["content"]["tool"] == "generate_image")
        self.assertEqual(tool["args"]["engine"], "zimage", "the director sent auto; the user's engine ran")

    async def test_a_deleted_picture_does_not_block_the_chat(self):
        faces = []
        for color in ((200, 80, 40), (40, 80, 200)):  # different pictures, or the library keeps one
            uploaded = await self.http.post("/v1/assets", files={"files": ("face.png", tiny_png(color), "image/png")})
            faces.append(uploaded.json()["assets"][0]["id"])
        sush, tina = faces
        chat = await self.new_chat(cast=[{"name": "Sush", "persona": "S.", "avatar_asset_id": sush},
                                         {"name": "Tina", "persona": "T.", "avatar_asset_id": tina}])
        self.assertEqual((await self.http.delete(f"/v1/assets/{sush}")).status_code, 200)
        calls = iter([[{"tool": "generate_image", "args": {"prompt": "Tina and Sush selfie in the studio",
                                                           "reference_asset_ids": [sush, tina]}}],
                      [{"tool": "set_avatar", "args": {"asset_id": "", "speaker": "Tina"}}]])

        def reply(body):
            actions = next(calls, [])
            return json.dumps({"say": "Ok.", "actions": actions, "done": not actions})

        self.atlas.reply = reply
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Tina, studio mein Sush ke saath selfie bhej"})
        view = await self.settle(chat)
        tools = {m["content"]["tool"]: m["content"] for m in view["messages"] if m["role"] == "tool"}
        self.assertTrue(tools["generate_image"]["ok"], tools["generate_image"].get("error"))
        self.assertNotIn(sush, tools["generate_image"]["args"]["reference_asset_ids"])
        self.assertIn(tina, tools["generate_image"]["args"]["reference_asset_ids"])
        self.assertTrue(tools["set_avatar"]["ok"], tools["set_avatar"].get("error"))
        cast = {m["display_name"]: m for m in view["session"]["cast"]}
        self.assertEqual(cast["Tina"]["avatar_asset_id"], "")
        self.assertEqual(cast["Sush"]["avatar_asset_id"], "", "the deleted picture is dropped, not kept")

    async def test_an_empty_set_persona_changes_nothing(self):
        calls = iter([[{"tool": "set_persona", "args": {}}],
                      [{"tool": "set_persona", "args": {"speaker": "Rebel", "name": "Rebecca"}}]])

        def reply(body):
            actions = next(calls, [])
            return json.dumps({"say": "Ok.", "actions": actions, "done": not actions})

        self.atlas.reply = reply
        chat = await self.new_chat(cast=[{"name": "Rebel", "persona": "Rebel runs the house."},
                                         {"name": "Sakshi", "persona": "S."}])
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "update the persona"})
        view = await self.settle(chat)
        errors = [m["content"].get("error") for m in view["messages"] if m["role"] == "tool"]
        self.assertIn("nothing was changed", errors[0])
        lead = view["session"]["cast"][0]
        self.assertEqual((lead["display_name"], lead["persona"]), ("Rebecca", "Rebel runs the house."),
                         "a rename alone keeps the persona")

    async def test_renaming_takes_the_current_name(self):
        def reply(body):
            if not any(m["role"] == "assistant" for m in body["messages"]):
                return json.dumps({"say": "Ok.", "actions": [
                    {"tool": "set_persona", "args": {"speaker": "Rebel", "name": "Rebecca", "persona": "Rebel."}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat(cast=[{"name": "Rebel", "persona": "Rebel."}, {"name": "Sakshi", "persona": "S."}])
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "change your persona name to Rebecca"})
        view = await self.settle(chat)
        self.assertEqual([m["display_name"] for m in view["session"]["cast"]], ["Rebecca", "Sakshi"])


if __name__ == "__main__":
    unittest.main()

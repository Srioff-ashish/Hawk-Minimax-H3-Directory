"""The character the user plays ("This is me"): in pictures as himself, never voiced by the model.

python -m unittest discover -s tests_api -p 'test_agent_me.py'
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api import cast_talk  # noqa: E402
from hawk_api.agent import cast_of  # noqa: E402
from test_agent import AgentHarness  # noqa: E402

NEETA = "Neeta, 45, a housewife."
ARJUN = "Arjun, 30, tall, lean, short black hair and a trimmed beard."


class TheUsersCharacter(AgentHarness):
    async def chat_with_me(self, **me) -> str:
        chat = await self.new_chat(persona=NEETA, name="Neeta")
        lead = cast_of(self.agent.get_session(chat))[0]
        response = await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": lead["id"], "name": "Neeta", "persona": NEETA},
            {"name": "Arjun", "persona": ARJUN, "me": True, **me}]})
        self.assertEqual(response.status_code, 200, response.text)
        return chat

    async def test_he_is_saved_and_kept(self):
        chat = await self.chat_with_me()
        cast = cast_of(self.agent.get_session(chat))
        self.assertEqual([(m["name"], bool(m.get("me"))) for m in cast], [("Neeta", False), ("Arjun", True)])
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()
        session = view.get("session", view)
        self.assertTrue(session["cast"][1]["me"])
        # Saving the cast without the field keeps it, like every other per-character setting.
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": cast[0]["id"], "name": "Neeta", "persona": NEETA}, {"id": cast[1]["id"], "name": "Arjun", "persona": ARJUN}]})
        self.assertTrue(cast_of(self.agent.get_session(chat))[1].get("me"))

    async def test_the_lead_and_two_of_them_are_refused(self):
        chat = await self.new_chat(persona=NEETA, name="Neeta")
        lead = cast_of(self.agent.get_session(chat))[0]
        first = await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": lead["id"], "name": "Neeta", "persona": NEETA, "me": True}, {"name": "Arjun", "persona": ARJUN}]})
        self.assertEqual(first.status_code, 422)
        two = await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"id": lead["id"], "name": "Neeta", "persona": NEETA}, {"name": "Arjun", "persona": ARJUN, "me": True},
            {"name": "Vikram", "persona": "Vikram, 35.", "me": True}]})
        self.assertEqual(two.status_code, 422)

    async def test_the_model_is_told_who_he_is_and_never_to_voice_him(self):
        chat = await self.chat_with_me()
        text = self.agent._persona_text(self.agent.get_session(chat))
        self.assertIn("You voice a cast of 1 character: Neeta.", text)
        self.assertIn("Arjun -- THIS IS THE USER", text)
        self.assertIn("never write his lines", text)
        self.assertIn(ARJUN, text, "how he looks, for the scenes")

    async def test_he_never_takes_a_turn(self):
        chat = await self.chat_with_me()
        cast = cast_of(self.agent.get_session(chat))
        names = ["Neeta", "Arjun"]
        for last_text in ("", "Arjun, what do you think?", "Neeta?"):
            self.assertEqual(cast_talk.next_speaker(cast, names, 0, last_text, [0]), 0, last_text)
            self.assertEqual(cast_talk.next_speaker(cast, names, None, last_text, []), 0, last_text)
        talk = await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 1})
        self.assertEqual(talk.status_code, 422, "he does not count towards the two who talk")

    async def test_a_line_written_in_his_name_is_dropped(self):
        import json

        chat = await self.chat_with_me()
        self.atlas.reply = lambda body: json.dumps({"lines": [
            {"speaker": "Arjun", "say": "I pull her close."}, {"speaker": "Neeta", "say": "Arjun, ruko..."}],
            "actions": [], "done": True})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Hi Neeta"})
        await self.settle(chat)
        said = [m["content"] for m in self.agent.store.messages(chat) if m["role"] == "assistant"]
        lines = [line for c in said for line in c.get("lines") or []]
        self.assertEqual([line["speaker"] for line in lines], ["Neeta"], "the user's words are the user's to write")

    async def test_a_picture_of_the_user_is_a_picture_of_him(self):
        chat = await self.chat_with_me()
        session = self.agent.get_session(chat)
        cast = cast_of(session)
        names = ["Neeta", "Arjun"]
        self.assertEqual(self.agent._subjects_for(cast, names, 0, {"make": "a selfie", "of": ["the user", "Neeta"]}),
                         ["Arjun", "Neeta"])
        of = self.agent._attribution(session, {"tool": "generate_image", "of": ["me", "Neeta"], "args": {"prompt": "x"}})["of"]
        self.assertEqual([p["name"] for p in of], ["Arjun", "Neeta"])
        named = self.agent._attribution(session, {"tool": "generate_image", "args": {"prompt": "Arjun kisses Neeta"}})["of"]
        self.assertEqual([p["name"] for p in named], ["Arjun", "Neeta"], "named in the prompt, like anyone")


if __name__ == "__main__":
    unittest.main()

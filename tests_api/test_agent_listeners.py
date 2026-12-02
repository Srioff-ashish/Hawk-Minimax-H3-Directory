"""Secret listeners: Kiti hears the user and Rebel talk without anyone knowing, has a one-on-one with the user that
starts from what she heard, then steps into Rebel's chat.

python -m unittest discover -s tests_api -p 'test_agent_listeners.py'
"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hawk_api.agent import cast_of  # noqa: E402
from test_agent import AgentHarness  # noqa: E402

KITI = "Kiti, 24, Rebel's best friend from college: sharp-tongued, flirty, jealous of Rebel."


class SecretListener(AgentHarness):
    async def rebel_chat(self) -> tuple[str, str]:
        chat = await self.new_chat(persona="Rebel, 25, a tattoo artist.", name="Rebel")
        return chat, cast_of(self.agent.get_session(chat))[0]["id"]

    def say(self, chat: str, user: str, reply: str = "", private_to: str = "") -> None:
        content = {"text": user, "attachments": []}
        if private_to:
            content["private_to"] = private_to
        self.agent.store.add_message(chat, "user", content)
        if reply:  # the reply to a whisper is private too, as the chat stores it
            self.agent.store.add_message(chat, "assistant", {"say": reply, "actions": [],
                                                             **({"private_to": private_to} if private_to else {})})

    async def add_kiti(self, chat: str, **extra):
        return await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Kiti", "persona": KITI, **extra})

    async def test_she_hears_from_now_on_but_nobody_in_the_chat_knows(self):
        chat, rebel = await self.rebel_chat()
        self.say(chat, "Before she was listening.", "Old news.")
        response = await self.add_kiti(chat)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual([l["name"] for l in response.json()["listeners"]], ["Kiti"])
        self.say(chat, "Tell me about Kiti.", "Kiti? She's cute but she gets jealous of me.")
        self.say(chat, "@Rebel I like you more than her.", private_to=rebel)

        session = self.agent.get_session(chat)
        self.assertEqual([m["name"] for m in cast_of(session)], ["Rebel"], "not in the cast")
        self.assertNotIn("Kiti, 24", self.agent._cast_text(session, cast_of(session)))
        self.assertNotIn("Kiti, 24", self.agent._memory_text(session))
        people = (await self.http.get("/v1/people")).json()["people"]
        self.assertNotIn("Kiti", [p["name"] for p in people], "not offered to other chats either")

        heard = "\n".join(self.agent._overheard_lines(session, self.agent.listeners_of(session)[0]))
        self.assertIn("she gets jealous of me", heard)
        self.assertNotIn("Old news", heard, "only from when she started listening")
        self.assertNotIn("I like you more", heard, "a whisper is for Rebel alone")

    async def test_one_on_one_starts_from_what_she_heard_and_is_the_same_chat_next_time(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        self.say(chat, "Is Kiti single?", "Yes, and she has a crush on you, don't tell her I said so.")
        response = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")
        self.assertEqual(response.status_code, 200, response.text)
        side = response.json()
        self.assertEqual([m["name"] for m in side["cast"]], ["Kiti"])
        self.assertEqual(side["side_of"], {"session_id": chat, "title": self.agent.get_session(chat)["title"], "name": "Kiti"})
        past = side["cast"][0]["past"]
        self.assertEqual(len(past), 1)
        self.assertIn("she has a crush on you", past[0]["text"])
        self.assertIn("do not know you heard", past[0]["text"])
        self.assertIn("she has a crush on you", self.agent._memory_text(self.agent.get_session(side["id"])),
                      "the one-on-one's prompts carry it")
        self.assertEqual(self.agent.listeners_of(self.agent.get_session(chat))[0]["side_session"], side["id"])

        self.say(chat, "What does Kiti drink?", "Cheap rum, always.")
        again = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()
        self.assertEqual(again["id"], side["id"], "the same one-on-one")
        self.assertEqual(len(again["cast"][0]["past"]), 1, "the overheard memory is replaced, not stacked")
        self.assertIn("Cheap rum", again["cast"][0]["past"][0]["text"])

    async def test_she_joins_with_the_one_on_one_and_what_she_heard(self):
        chat, rebel = await self.rebel_chat()
        await self.add_kiti(chat)
        self.say(chat, "Kiti is coming over later.", "Ugh, fine.")
        side = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()["id"]
        self.say(side, "Just us now.", "I know what Rebel said about me.")
        kept = self.agent.get_session(side)
        kept["cast"][0]["growth"] = ["Teases the user about Rebel."]
        kept["cast"][0]["feelings"] = {"user": ["wants him for herself"]}
        self.agent.store.save_session(kept)
        self.say(chat, "Last thing before she walks in.", "Shh.")

        response = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/join", json={"announce": True})
        self.assertEqual(response.status_code, 200, response.text)
        session = self.agent.get_session(chat)
        self.assertEqual([m["name"] for m in session["cast"]], ["Rebel", "Kiti"])
        self.assertEqual(self.agent.listeners_of(session), [])
        kiti = session["cast"][1]
        self.assertEqual(kiti["growth"], ["Teases the user about Rebel."], "who she became one-on-one")
        self.assertEqual(kiti["feelings"]["user"], ["wants him for herself"])
        memories = "\n".join(p["text"] for p in kiti["past"])
        self.assertIn("Last thing before she walks in", memories, "what she heard, up to the moment she joined")
        self.assertIn("I know what Rebel said about me", memories, "the one-on-one")
        self.assertEqual(sum("listening in secret" in p["from"] for p in kiti["past"]), 1)
        self.assertEqual(sum(p["from"] == "Kiti (alone)" for p in kiti["past"]), 1, "the one-on-one once, not twice")
        self.assertNotIn("Ugh, fine", self.agent._memory_text(session, viewer=rebel), "Rebel knows none of it")
        last = self.agent.store.messages(chat)[-1]
        self.assertEqual(last["content"], {"text": "Kiti walks in.", "attachments": [], "narration": True})

    async def test_without_a_one_on_one_she_joins_with_what_she_heard(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        self.say(chat, "Kiti owes me money.", "She always does.")
        response = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/join")
        self.assertEqual(response.status_code, 200, response.text)
        kiti = self.agent.get_session(chat)["cast"][1]
        self.assertEqual(kiti["persona"], KITI)
        self.assertIn("She always does.", kiti["past"][0]["text"])
        self.assertNotEqual(self.agent.store.messages(chat)[-1]["content"].get("text"), "Kiti walks in.", "quiet by default")

    async def test_a_long_chat_is_summarised_but_its_end_is_kept_word_for_word(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        for n in range(60):
            self.say(chat, f"Question {n} about the party and who is coming.", f"Answer {n}: everyone, and Kiti too.")
        self.atlas.reply = lambda body: json.dumps({"memory": "You heard them plan a party you were invited to."})
        side = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()
        text = side["cast"][0]["past"][0]["text"]
        self.assertIn("plan a party", text)
        self.assertIn("Answer 59: everyone, and Kiti too.", text)
        self.assertLessEqual(len(text), 4000)

    async def test_a_persona_is_drafted_from_what_the_chat_says(self):
        chat, _ = await self.rebel_chat()
        self.say(chat, "Who is Kiti?", "Kiti is my college friend, 24, red hair, never shuts up.")
        self.atlas.reply = lambda body: json.dumps({"persona": "Kiti, 24, Rebel's red-haired college friend."})
        drafted = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/draft", json={"name": "Kiti"})
        self.assertEqual(drafted.json(), {"persona": "Kiti, 24, Rebel's red-haired college friend."})
        prompt = self.atlas.requests[-1]["messages"][1]["content"]
        self.assertIn("never shuts up", prompt)

        self.atlas.reply = lambda body: "no json here"
        fallback = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/draft", json={"name": "Kiti"})).json()
        self.assertIn("red hair", fallback["persona"])

        added = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Kiti", "draft": True})
        self.assertEqual(added.status_code, 201, added.text)
        unknown = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Zara", "draft": True})
        self.assertEqual(unknown.status_code, 201, "a name alone is enough to start")
        self.assertEqual(unknown.json()["listeners"][1]["persona"], "Zara, an adult.")
        nobody = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/draft", json={"name": "Zara"})
        self.assertEqual(nobody.status_code, 422, "the chat never mentioned her")

    async def test_limits(self):
        chat, _ = await self.rebel_chat()
        self.assertEqual((await self.add_kiti(chat)).status_code, 201)
        self.assertEqual((await self.add_kiti(chat)).status_code, 409, "already listening")
        same = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Rebel", "persona": "x"})
        self.assertEqual(same.status_code, 409, "already in the chat")
        empty = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Zara"})
        self.assertEqual(empty.status_code, 422, "needs a persona or a draft")
        await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Zara", "persona": "Zara."})
        third = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Mira", "persona": "Mira."})
        self.assertEqual(third.status_code, 422)
        gone = await self.http.delete(f"/v1/agent/sessions/{chat}/listeners/Zara")
        self.assertEqual([l["name"] for l in gone.json()["listeners"]], ["Kiti"])
        missing = await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Zara/alone")
        self.assertEqual(missing.status_code, 404)

    async def test_with_someone_listening_an_at_name_message_is_always_a_whisper(self):
        chat, rebel = await self.rebel_chat()
        session = self.agent.get_session(chat)
        self.assertEqual(self.agent._whisper_target(session, "@Rebel a surprise for you"), "", "one character, whispers off")
        await self.add_kiti(chat)
        session = self.agent.get_session(chat)
        self.assertEqual(self.agent._whisper_target(session, "@Rebel a surprise for you"), rebel)
        self.assertEqual(self.agent._whisper_target(session, "@Kiti hi"), "", "the listener is not someone to whisper to")
        self.assertEqual(self.agent._whisper_target(session, "no at sign"), "")

    async def test_at_her_name_includes_her_and_talking_about_her_does_not(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Is Kiti seeing anyone?"})
        await self.settle(chat)
        session = self.agent.get_session(chat)
        self.assertEqual([l["name"] for l in self.agent.listeners_of(session)], ["Kiti"], "talking about her: still listening")
        self.assertEqual([m["name"] for m in cast_of(session)], ["Rebel"])

        response = await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Come on out, @Kiti."})
        self.assertEqual(response.status_code, 202, response.text)
        await self.settle(chat)
        session = self.agent.get_session(chat)
        self.assertEqual(self.agent.listeners_of(session), [])
        self.assertEqual([m["name"] for m in cast_of(session)], ["Rebel", "Kiti"])
        self.assertIn("Is Kiti seeing anyone?", "\n".join(p["text"] for p in cast_of(session)[1]["past"]))
        sent = [m for m in self.agent.store.messages(chat) if m["role"] == "user"][-1]
        self.assertNotIn("private_to", sent["content"], "including her is not a whisper")

    async def test_back_to_listening_undoes_a_join(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        side = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()["id"]
        self.say(chat, "Kiti is late again.", "Classic Kiti.")
        await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/join")
        self.assertEqual(self.agent.public(self.agent.get_session(chat))["can_listen"], ["Kiti"])
        response = await self.http.post(f"/v1/agent/sessions/{chat}/cast/Kiti/listen")
        self.assertEqual(response.status_code, 200, response.text)
        session = self.agent.get_session(chat)
        self.assertEqual([m["name"] for m in cast_of(session)], ["Rebel"])
        kiti = self.agent.listeners_of(session)[0]
        self.assertEqual(kiti["side_session"], side, "the same one-on-one")
        self.say(chat, "Anyway, she owes me money.")
        heard = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()["text"]
        self.assertIn("Kiti is late again", heard, "what she heard before joining")
        self.say(side, "Our secret, ok?", "Always.")
        alone = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()["alone"]
        self.assertIn("Our secret, ok?", alone, "what she brings from the one-on-one is shown too")
        self.assertIn("she owes me money", heard, "and from now on")
        self.assertEqual(response.json()["can_listen"], [])
        self.assertEqual((await self.http.post(f"/v1/agent/sessions/{chat}/cast/Rebel/listen")).status_code, 422)

    async def test_a_character_who_joined_before_this_existed_keeps_what_she_overheard(self):
        chat, _ = await self.rebel_chat()
        session = self.agent.get_session(chat)
        cast = [dict(m) for m in cast_of(session)] + [{"name": "Kiti", "persona": KITI, "growth": [], "feelings": {},
                                                        "canon": [], "past": [{"from": "Chat (listening in secret)",
                                                                               "text": "Rebel said Kiti cheats at cards.", "at": 1}]}]
        self.agent.update_session(chat, cast=cast)
        self.assertEqual(self.agent.public(self.agent.get_session(chat))["can_listen"], ["Kiti"])
        await self.http.post(f"/v1/agent/sessions/{chat}/cast/Kiti/listen")
        heard = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()["text"]
        self.assertIn("Kiti cheats at cards", heard)

    async def test_stopping_then_starting_again_brings_her_back_as_she_was(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        self.say(chat, "Kiti broke my lamp.", "Of course she did.")
        side = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()["id"]
        self.say(chat, "She also ate my cake.", "Typical.")
        await self.http.delete(f"/v1/agent/sessions/{chat}/listeners/Kiti")
        self.assertEqual(self.agent.listeners_of(self.agent.get_session(chat)), [])
        response = await self.http.post(f"/v1/agent/sessions/{chat}/listeners", json={"name": "Kiti", "draft": True})
        self.assertEqual(response.status_code, 201, response.text)
        kiti = self.agent.listeners_of(self.agent.get_session(chat))[0]
        self.assertEqual(kiti["persona"], KITI, "her persona, not a new draft")
        self.assertEqual(kiti["side_session"], side, "her one-on-one")
        heard = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()["text"]
        self.assertIn("Kiti broke my lamp", heard, "what she overheard before")
        self.assertNotIn("stepped into the chat", heard, "she has not joined")
        self.assertIn("She also ate my cake", heard, "and what was said after her memory was last written")
        self.assertEqual(heard.count("Kiti broke my lamp"), 1, "not twice")

    async def test_she_knows_the_scene_and_the_events_not_just_the_words(self):
        chat, rebel = await self.rebel_chat()
        session = self.agent.get_session(chat)
        session["story"] = ["Rebel and the user drove to Alibaug.", "They are swimming in the villa pool at night."]
        self.agent.store.save_session(session)
        await self.add_kiti(chat)
        self.say(chat, "Race you to the deep end.", "You're on.")
        self.agent.store.add_message(chat, "note", {"text": "Rebel lost her bikini top in the pool.", "kind": "canon", "speaker": "Rebel"})
        self.say(chat, "@Rebel the ring is in my bag.", "Oh my god.", private_to=rebel)
        self.agent.store.add_message(chat, "note", {"text": "The user plans to propose to Rebel.", "kind": "canon", "speaker": "Rebel"})
        session = self.agent.get_session(chat)
        session["story"] = session["story"] + ["Rebel lost her top in the pool."]
        self.agent.store.save_session(session)

        heard = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()
        text = heard["text"]
        self.assertIn("swimming in the villa pool", text, "the scene she walked into")
        self.assertIn("What happened while you listened:\n- Rebel lost her top in the pool.", text)
        self.assertIn("Rebel lost her bikini top in the pool.", text, "the event noted after what she heard")
        self.assertNotIn("propose", text, "an event from a whisper stays private")
        self.assertNotIn("ring is in my bag", text)
        self.assertEqual(heard["lines"], 3)
        self.assertEqual([l["name"] for l in self.agent.listeners_of(self.agent.get_session(chat))], ["Kiti"],
                         "checking changes nothing")

    async def test_what_she_already_knew_is_drafted_from_the_story_and_remembered(self):
        chat, _ = await self.rebel_chat()
        session = self.agent.get_session(chat)
        session["story"] = ["Rebel moved to Bandra.", "Rebel and the user started dating.", "They are at the pool."]
        self.agent.store.save_session(session)
        await self.add_kiti(chat)
        draft = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/context")).json()
        self.assertEqual(draft, {"context": "- Rebel moved to Bandra.\n- Rebel and the user started dating.\n- They are at the pool.",
                                 "saved": False})
        saved = await self.http.put(f"/v1/agent/sessions/{chat}/listeners/Kiti/context",
                                    json={"context": "Kiti knows Rebel and the user started dating last month."})
        self.assertEqual(saved.status_code, 200, saved.text)
        again = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/context")).json()
        self.assertEqual(again, {"context": "Kiti knows Rebel and the user started dating last month.", "saved": True})
        text = (await self.http.get(f"/v1/agent/sessions/{chat}/listeners/Kiti/heard")).json()["text"]
        self.assertIn("What you already knew before you started listening:\nKiti knows Rebel and the user started dating", text)
        side = (await self.http.post(f"/v1/agent/sessions/{chat}/listeners/Kiti/alone")).json()
        self.assertIn("started dating last month", side["cast"][0]["past"][0]["text"])

    async def test_saving_the_cast_keeps_the_listener(self):
        chat, _ = await self.rebel_chat()
        await self.add_kiti(chat)
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [{"name": "Rebel", "persona": "Rebel, 25."}]})
        self.assertEqual([l["name"] for l in self.agent.listeners_of(self.agent.get_session(chat))], ["Kiti"])


if __name__ == "__main__":
    unittest.main()

"""Planner model options and the autonomous agent, end to end against a fake ComfyUI
and a fake Atlas with scripted model replies.

    python -m unittest tests_api.test_agent
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests_api"))

try:
    import httpx
    import uvicorn
    from aiohttp import web

    from hawk_api import agent as agent_module
    from hawk_api import cast_talk
    from hawk_api.agent import AgentService, AgentStore, parse_reply
    from hawk_api.app import create_app
    from hawk_api.config import Settings
    from test_gateway import PNG, TOKEN, FakeComfy, free_port
except ImportError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"agent test dependencies missing: {exc}")

DEEPSEEK = {"id": "deepseek-ai/deepseek-v4.1-flash", "name": "DeepSeek V4.1 Flash", "input_modalities": ["text", "image"],
            "output_modalities": ["text"], "context_length": 1048576, "pricing": {"prompt": "0.0000003", "completion": "0.0000012"}}
#: What a provider's /models returns. The pod's own summary default has to be in here, because a role that
#: names a model the provider does not serve now falls through to the next id in its chain -- correct, but it
#: would make these tests assert a fallback rather than the behaviour they are about.
MODELS = [
    {"id": "xai/grok-4.3", "name": "Grok 4.3", "input_modalities": ["text", "image"], "output_modalities": ["text"],
     "context_length": 1000000, "pricing": {"prompt": "0.00000125", "completion": "0.0000025"}},
    {"id": "openai/gpt-image-2", "name": "GPT Image 2", "input_modalities": ["text"], "output_modalities": ["image"], "pricing": {}},
    {"id": "anthropic/claude-opus-4.8-coding", "name": "Opus coding", "input_modalities": ["text"], "output_modalities": ["text"], "pricing": {}},
    {"id": "xai/grok-4.6", "name": "Grok 4.6", "input_modalities": ["text", "image"], "output_modalities": ["text"],
     "context_length": 500000, "pricing": {"prompt": "0.000002", "completion": "0.000006", "input_cache_read": "0.0000005"}},
    DEEPSEEK,
]


class FakeAtlas:
    def __init__(self):
        self.requests: list[dict] = []
        self.reply = lambda body: json.dumps({"say": "hi", "actions": [], "done": True})
        self.delay = 0.0
        self.app = web.Application()
        self.image_requests: list[dict] = []
        self.polls = 0
        self.model_list = MODELS
        self.fail_vision: set[str] = set()  # these models answer 400 to calls with images
        self.fail_models: set[str] = set()  # these models answer 404, the way a rate-limited or dropped one does
        self.usage = {"prompt_tokens": 1000, "completion_tokens": 100}
        self.app.add_routes([web.get("/v1/models", self.models), web.post("/v1/chat/completions", self.chat),
                             web.post("/api/v1/model/generateImage", self.generate), web.get("/api/v1/model/prediction/{pid}", self.prediction)])

    async def models(self, _request):
        return web.json_response({"data": self.model_list})

    async def generate(self, request):
        self.image_requests.append(await request.json())
        return web.json_response({"code": 200, "data": {"id": f"pred{len(self.image_requests)}"}})

    async def prediction(self, request):
        self.polls += 1
        payload = self.image_requests[-1]
        if self.polls % 2:  # one "processing" poll before each result
            return web.json_response({"data": {"status": "processing"}})
        outputs = ["data:image/png;base64," + base64.b64encode(tiny_png()).decode()] * payload.get("n", 1)
        return web.json_response({"data": {"status": "completed", "outputs": outputs}})

    async def chat(self, request):
        body = await request.json()
        self.requests.append(body)
        if self.delay:
            await asyncio.sleep(self.delay)
        if body["model"] in self.fail_vision and isinstance(body["messages"][0]["content"], list):
            return web.json_response({"error": {"message": "content policy: image rejected"}}, status=400)
        if body["model"] in self.fail_models:
            return web.json_response({"error": {"message": "no endpoints found"}}, status=404)
        text = self.reply(body)
        return web.json_response({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                  "usage": self.usage})


def tiny_png(color=(200, 80, 40), size=(96, 64)) -> bytes:
    try:
        from PIL import Image
    except ImportError:
        return PNG
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def tool_result(body: dict, tool: str) -> dict:
    for message in reversed(body["messages"]):
        match = re.search(rf"TOOL RESULT {tool}: (.*?)(?:\n\nTOOL RESULT|\Z)", message["content"], re.S)
        if message["role"] == "user" and match:
            return json.loads(match.group(1))
    raise AssertionError(f"no {tool} result in the conversation")


def tool_result_text(content: str, tool: str) -> str:
    match = re.search(rf"TOOL RESULT {tool}: (.*?)(?:\n\nTOOL RESULT|\Z)", content, re.S)
    assert match, f"no {tool} result"
    return match.group(1)


def speaking_character(body: dict) -> str | None:
    """The character whose turn a recorded call is, or None when it is not a character turn.

    Not messages[0]: the rules shared by every character lead the prompt so that they cache, and who you are
    is sent below the conversation. Two characters speaking in turn used to share no leading bytes at all,
    and on the pod group chats cached at 21-55% against 88-91% for single-persona ones.
    """
    system = "\n".join(str(m["content"]) for m in body.get("messages") or [] if m["role"] == "system")
    if "one of the characters in a group chat" not in system:
        return None
    found = re.search(r"^YOU ARE (.+)$", system, re.MULTILINE)
    return found.group(1).strip() if found else None


def last_user(body: dict) -> str:
    """The newest user turn in a prompt.

    Not messages[-1]: the volatile block (character state and recalled facts) is sent below the history, so
    that a turn which changes it re-reads only itself instead of the whole conversation. On the pod that was
    the difference between a 98% and a 1% cached prompt.
    """
    return next((str(m["content"]) for m in reversed(body.get("messages") or []) if m["role"] == "user"), "")


def is_summary(body: dict) -> bool:
    """Whether a recorded call is one of the two summarisers rather than a director or character turn.

    Both summarisers now ask for a JSON object, because the graph's facts ride in the same call they always
    made, so response_format no longer tells them apart. Their prompts do.
    """
    system = str((body.get("messages") or [{}])[0].get("content") or "")
    return system.startswith("Summarise the conversation") or "Write your own memory of the conversation" in system


def assistant_turns(body: dict) -> int:
    return sum(1 for message in body["messages"] if message["role"] == "assistant")


class AGroupShotsReferences(unittest.TestCase):
    """Which faces a group shot actually carries, and how the engine is told whose is whose."""

    def setUp(self):
        from hawk_api import cast_talk

        self.cast_talk = cast_talk

    def test_each_reference_is_named_so_the_faces_are_not_guessed(self):
        # Several references arrive as an ordered list with nothing labelling them, so "the three of us on
        # the terrace" leaves the model to guess whose face is whose -- and a group shot of the wrong faces
        # is exactly the complaint.
        text = self.cast_talk.reference_key(
            "The three of us on the terrace at sunset.",
            [("Tiya", "a1"), ("Riya", "b2"), ("Piya", "c3")], [])
        self.assertIn("<image1> is Tiya.", text)
        self.assertIn("<image2> is Riya.", text)
        self.assertIn("<image3> is Piya.", text)
        self.assertIn("The three of us on the terrace at sunset.", text, "the character's own words survive")

    def test_a_single_reference_is_not_tagged(self):
        # One image needs no numbering, and Qwen's own rewriter refers to a lone reference in words.
        text = self.cast_talk.reference_key("A selfie on the balcony.", [("Riti", "a1")], [])
        self.assertNotIn("<image1>", text)
        self.assertIn("Keep Riti's face exactly as in the reference image.", text)

    def test_a_character_with_no_avatar_is_named_rather_than_dropped(self):
        # She used to vanish from the call with nothing said: two subjects, one reference, one invented face.
        text = self.cast_talk.reference_key("Us two on the terrace.", [("Riti", "a1")], ["Nikki"])
        self.assertIn("no reference for Nikki", text)
        self.assertIn("draw her from the description", text)

    def test_several_missing_avatars_read_as_a_group(self):
        text = self.cast_talk.reference_key("All of us.", [("Riti", "a1")], ["Nikki", "Roks"])
        self.assertIn("no reference for Nikki, Roks", text)
        self.assertIn("draw them from the description", text)

    def test_with_no_references_at_all_the_description_stands_alone(self):
        text = self.cast_talk.reference_key("A street at night.", [], [])
        self.assertEqual(text, "A street at night.", "nothing to say about references there is none of")


class AgentHarness(unittest.IsolatedAsyncioTestCase):
    """The fixtures: a fake ComfyUI, a fake chat provider and a running API. No tests of its own, so a
    test file in another module can subclass it without re-running everything in this one."""

    async def asyncSetUp(self):
        self.saved = {name: getattr(agent_module, name) for name in ("WAIT_POLL_SECONDS", "MAX_STEPS", "MEMORY_CAPTURE")}
        agent_module.WAIT_POLL_SECONDS = 0.05
        agent_module.MEMORY_CAPTURE = False  # the long-term memory call is off here: many tests count model calls
        self.fake, self.atlas = FakeComfy(), FakeAtlas()
        self.runners = []
        comfy_port, atlas_port, api_port = free_port(), free_port(), free_port()
        for app, port in ((self.fake.app, comfy_port), (self.atlas.app, atlas_port)):
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            self.runners.append(runner)
        self.base = f"http://127.0.0.1:{api_port}"
        settings = Settings(
            token=TOKEN, comfy_url=f"http://127.0.0.1:{comfy_port}", public_base_url=self.base,
            data_dir=tempfile.mkdtemp(prefix="hawk_agent_test_"), lora_cache_seconds=0, reconcile_seconds=0.3,
            atlas_url=f"http://127.0.0.1:{atlas_port}/v1", atlas_api_key="test-atlas-key",
        )
        self.app = create_app(settings)
        self.agent = self.app.state.agent
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=api_port, log_level="warning"))
        self.server_task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            await asyncio.sleep(0.02)
        self.http = httpx.AsyncClient(base_url=self.base, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=10)
        await asyncio.sleep(0.2)

    async def asyncTearDown(self):
        for name, value in self.saved.items():
            setattr(agent_module, name, value)
        await self.http.aclose()
        self.server.should_exit = True
        await self.server_task
        for runner in self.runners:
            await runner.cleanup()

    async def new_chat(self, **body) -> str:
        response = await self.http.post("/v1/agent/sessions", json=body)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    async def settle(self, session_id: str, timeout: float = 15.0) -> dict:
        deadline = asyncio.get_event_loop().time() + timeout
        while True:
            view = (await self.http.get(f"/v1/agent/sessions/{session_id}")).json()
            if view["session"]["status"] not in ("running", "stopping"):
                return view
            if asyncio.get_event_loop().time() > deadline:
                self.fail(f"agent still running: {view}")
            await asyncio.sleep(0.05)

    async def planner_system_message(self, body: dict) -> str:
        """Start a plan, wait for it, and return the system message its LLM call carried."""
        plan = (await self.http.post("/v1/plans", json=body)).json()
        deadline = asyncio.get_event_loop().time() + 5
        while True:
            job = (await self.http.get(f"/v1/jobs/{plan['id']}")).json()
            if job["status"] in ("done", "failed"):
                break
            if asyncio.get_event_loop().time() > deadline:
                self.fail(f"plan never finished: {job}")
            await asyncio.sleep(0.02)
        planner_calls = [r for r in self.atlas.requests if "BRIEF:" in json.dumps(r["messages"][-1]["content"])]
        self.assertTrue(planner_calls, "the gateway should have made a planner call")
        return planner_calls[-1]["messages"][0]["content"]


class HiddenShots(AgentHarness):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.made = 0

        def unique_png():  # a new picture each time: identical bytes come back as the asset already stored
            from PIL import Image

            self.made += 1
            buffer = io.BytesIO()
            Image.new("RGB", (8, 8), (self.made * 7 % 256, self.made * 13 % 256, self.made % 256)).save(buffer, format="PNG")
            return buffer.getvalue()

        patcher = mock.patch.object(sys.modules[__name__], "tiny_png", unique_png)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_identical_bytes_never_move_the_avatar_into_hidden_shots(self):
        chat = await self.hidden_on()
        avatar = await self.avatar(chat)
        same = self.agent.service.store.get_asset(avatar)
        with mock.patch.object(self.agent.service, "generate_images", mock.AsyncMock(return_value={"assets": [{**same, "duplicate": True}]})):
            response = await self.shoot(chat)
        self.assertEqual(response.status_code, 422, response.text)
        self.assertNotEqual(self.agent.service.store.get_asset(avatar)["collection"], "Hidden shots")

    async def avatar(self, chat, source=None):
        made = (await self.http.post("/v1/images", json={"prompt": "Maya, a dancer"})).json()["assets"][0]["id"]
        if source is not None:
            asset = self.agent.service.store.get_asset(made)
            asset["source"] = {**asset["source"], **source}
            self.agent.service.store.add_asset(asset)
        patched = await self.http.patch(f"/v1/agent/sessions/{chat}", json={"avatar_asset_id": made})
        self.assertEqual(patched.status_code, 200, patched.text)
        return made

    async def hidden_on(self, **chat):
        chat = await self.new_chat(persona="Maya, a 28 year old dancer", name="Maya", model="xai/grok-4.6", **chat)
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"hidden_mode": True})
        return chat

    async def shoot(self, chat, description="Dancing on a rooftop at dusk", **body):
        return await self.http.post(f"/v1/agent/sessions/{chat}/hidden-shots", json={"description": description, **body})

    async def test_it_is_off_in_every_new_chat_and_refused_while_off(self):
        chat = await self.new_chat(persona="Maya", model="xai/grok-4.6", hidden_mode=True)
        self.assertFalse((await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]["hidden_mode"],
                         "a new chat can't start in hidden mode")
        await self.avatar(chat)
        before = len(self.agent.service.store.all_assets())
        response = await self.shoot(chat)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(self.agent.service.store.all_assets()), before, "nothing is made")




    async def test_no_avatar_and_under_18_are_refused(self):
        chat = await self.hidden_on()
        self.assertIn("no avatar", (await self.shoot(chat)).text)
        await self.avatar(chat)
        response = await self.shoot(chat, "a schoolgirl dancing")
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("under 18", response.text)

    async def test_no_character_or_tool_ever_sees_a_shot(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        secret = "Rooftop dusk zebrawood"
        shot = (await self.shoot(chat, secret)).json()["assets"][0]
        session = self.agent.get_session(chat)
        prompt = json.dumps(await self.agent._build_messages(session))
        for trace in (secret, shot["id"], "hidden_mode", "hidden-shot", "Hidden shots"):
            self.assertNotIn(trace, prompt)
        self.assertNotIn(secret, self.agent._transcript(session, "main", ["Maya"]))
        self.assertEqual(self.agent.store.messages(chat), [], "nothing was written to the chat")
        refs = await self.agent._call_mcp("list_references", {"limit": 200})
        self.assertIn(shot["id"], [a["id"] for a in refs["assets"]], "the raw tool does list it")
        cleaned = self.agent._without_hidden_shots("list_references", refs)
        self.assertNotIn(shot["id"], [a["id"] for a in cleaned["assets"]])
        self.assertEqual(cleaned["total"], refs["total"] - 1)
        kept = self.agent._without_hidden_shots("list_collections", await self.agent._call_mcp("list_collections", {}))
        self.assertNotIn("Hidden shots", json.dumps(kept))
        self.assertNotIn("hidden-shot", json.dumps(kept))

    async def hidden_agent_turn(self, chat, text="She's dancing, get a shot", settle=True):
        response = await self.http.post(f"/v1/agent/sessions/{chat}/hidden-messages", json={"text": text})
        if settle and response.status_code == 202:
            for _ in range(200):
                state = (await self.http.get(f"/v1/agent/sessions/{chat}/hidden-shots")).json()
                if not state["working"]:
                    return response, state
                await asyncio.sleep(0.05)
            self.fail("the hidden agent never finished")
        return response, None

    async def test_the_hidden_agent_plans_and_makes_shots_the_chat_never_hears_about(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        secret = "rooftop zebrawood at dusk"
        self.atlas.reply = lambda body: json.dumps({"say": "Two angles coming.", "actions": [
            {"tool": "image", "args": {"description": f"Wide shot, {secret}"}},
            {"tool": "image", "args": {"description": f"Close shot, {secret}"}}]})
        response, state = await self.hidden_agent_turn(chat)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(len(state["images"]), 2)
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])
        self.assertEqual(state["messages"][1]["content"]["text"], "Two angles coming.")
        self.assertEqual(self.agent.store.messages(chat), [], "nothing reached the chat, not even a note")

        session = self.agent.get_session(chat)
        prompt = json.dumps(await self.agent._build_messages(session))
        for trace in (secret, "Two angles", "dancing, get a shot", state["images"][0]["id"]):
            self.assertNotIn(trace, prompt)
        self.assertNotIn(secret, self.agent._transcript(session, "main", []))

    async def test_the_hidden_agent_reads_the_chat_but_only_one_way_and_keeps_its_own_history(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        self.agent.store.add_message(chat, "user", {"text": "Show me your new routine", "attachments": []})
        seen = []

        def reply(body):
            seen.append(json.dumps(body["messages"]))
            return json.dumps({"say": "Noted.", "actions": []})

        self.atlas.reply = reply
        await self.hidden_agent_turn(chat, "first hidden note")
        await self.hidden_agent_turn(chat, "second hidden note")
        self.assertIn("Show me your new routine", seen[-1])
        self.assertIn("first hidden note", seen[-1])
        self.assertIn("second hidden note", seen[-1])

    async def test_the_hidden_agent_is_held_to_the_same_checks_and_a_cap(self):
        chat = await self.new_chat(persona="Maya", model="xai/grok-4.6")
        off, _ = await self.hidden_agent_turn(chat)
        self.assertEqual(off.status_code, 409, "off by default, and no model is called")
        chat = await self.hidden_on()
        uploaded = await self.http.post("/v1/assets", files={"files": ("face.png", PNG, "image/png")})
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"avatar_asset_id": uploaded.json()["assets"][0]["id"]})
        calls = len(self.atlas.requests)
        refused, _ = await self.hidden_agent_turn(chat)
        self.assertEqual(refused.status_code, 422, refused.text)
        self.assertEqual(len(self.atlas.requests), calls, "refused before any model call")

        chat = await self.hidden_on()
        await self.avatar(chat)
        self.atlas.reply = lambda body: json.dumps({"say": "", "actions": [
            {"tool": "image", "args": {"description": f"Shot {n}"}} for n in range(9)]})
        _, state = await self.hidden_agent_turn(chat)
        self.assertEqual(len(state["images"]), 4, "one instruction makes at most four")

    async def test_the_hidden_agent_makes_an_avatar_then_shoots_with_it(self):
        chat = await self.hidden_on()
        seen = []

        def reply(body):
            seen.append(json.dumps(body["messages"]))
            return json.dumps({"say": "Face first, then the shot.", "actions": [
                {"tool": "avatar", "args": {"description": "Portrait of Maya, head and shoulders", "of": ["Maya"]}},
                {"tool": "image", "args": {"description": "Maya dancing on a rooftop", "of": ["Maya"]}}]})

        self.atlas.reply = reply
        _, state = await self.hidden_agent_turn(chat, "generate base and avatar image")
        self.assertIn("no avatar yet", seen[0])
        avatar = self.agent.get_session(chat)["avatar_asset_id"]
        self.assertTrue(avatar, state["messages"][-1]["content"])
        self.assertEqual(state["messages"][-1]["content"]["errors"], [])
        self.assertNotEqual(self.agent.service.store.get_asset(avatar)["collection"], "Hidden shots",
                            "the avatar is the character's everyday face, not a hidden shot")
        self.assertEqual(len(state["images"]), 1, "the shot after it was made with the new face")

        self.atlas.reply = lambda body: json.dumps({"say": "", "actions": [
            {"tool": "avatar", "args": {"description": "Another portrait", "of": ["Maya"]}}]})
        _, state = await self.hidden_agent_turn(chat, "new avatar")
        self.assertIn("already has an avatar", " ".join(state["messages"][-1]["content"]["errors"]))
        self.assertEqual(self.agent.get_session(chat)["avatar_asset_id"], avatar, "kept unless replace is asked")

    async def test_an_unusable_reply_is_reported_in_the_hidden_log_only(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        self.atlas.reply = lambda body: "not json at all"
        _, state = await self.hidden_agent_turn(chat)
        self.assertTrue(state["messages"][-1]["content"]["errors"])
        self.assertEqual(self.agent.store.messages(chat), [])

    async def test_deleting_a_chat_removes_its_hidden_log(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        self.atlas.reply = lambda body: json.dumps({"say": "ok", "actions": []})
        await self.hidden_agent_turn(chat)
        await self.http.delete(f"/v1/agent/sessions/{chat}")
        self.assertEqual(self.agent.store.hidden_messages(chat), [])

    async def group(self):
        chat = await self.hidden_on()
        asha, rohan = await self.avatar(chat), await self.avatar(chat)
        await self.http.patch(f"/v1/agent/sessions/{chat}", json={"cast": [
            {"name": "Asha", "persona": "Asha, 30", "avatar_asset_id": asha},
            {"name": "Rohan", "persona": "Rohan, 34", "avatar_asset_id": rohan},
            {"name": "Meera", "persona": "Meera, 29", "avatar_asset_id": ""}]})
        return chat, asha, rohan

    async def test_a_direct_group_shot_carries_every_face_by_name(self):
        chat, asha, rohan = await self.group()
        response = await self.shoot(chat, "Talking in the studio", members=["Asha", "Rohan"])
        self.assertEqual(response.status_code, 201, response.text)
        shot = response.json()["assets"][0]
        self.assertEqual(shot["source"]["references"], [asha, rohan])
        self.assertEqual(shot["source"]["hidden_of"], ["Asha", "Rohan"])
        self.assertIn("<image1> is Asha.", shot["source"]["prompt"])
        self.assertIn("<image2> is Rohan.", shot["source"]["prompt"])

    async def test_one_person_who_fails_refuses_the_whole_group_shot(self):
        chat, *_ = await self.group()
        response = await self.shoot(chat, "All three", members=["Asha", "Meera"])
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("Meera has no avatar", response.text)

    async def test_the_agent_makes_individual_and_group_shots_from_the_people_available(self):
        chat, asha, rohan = await self.group()
        seen = []

        def reply(body):
            seen.append(json.dumps(body["messages"]))
            return json.dumps({"say": "Both.", "actions": [
                {"tool": "image", "args": {"description": "Just Rohan", "of": ["rohan"]}},
                {"tool": "image", "args": {"description": "The two of them", "of": ["Asha", "Rohan"]}}]})

        self.atlas.reply = reply
        response, state = await self.hidden_agent_turn(chat)  # nobody ticked: it chooses from those who qualify
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(state["messages"][0]["content"]["of"], ["Asha", "Rohan"], "Meera has no avatar, so isn't offered")
        self.assertIn("- Rohan:", seen[0])
        self.assertNotIn("- Meera:", seen[0])
        refs = sorted(a["source"]["references"] for a in state["images"])
        self.assertEqual(refs, sorted([[rohan], [asha, rohan]]))

    async def test_the_agent_cannot_widen_a_shot_past_who_was_ticked(self):
        chat, asha, rohan = await self.group()
        self.atlas.reply = lambda body: json.dumps({"say": "", "actions": [
            {"tool": "image", "args": {"description": "Group", "of": ["Asha", "Rohan"]}}]})
        response = await self.http.post(f"/v1/agent/sessions/{chat}/hidden-messages", json={"text": "Asha alone", "members": ["Asha"]})
        self.assertEqual(response.status_code, 202, response.text)
        for _ in range(200):
            state = (await self.http.get(f"/v1/agent/sessions/{chat}/hidden-shots")).json()
            if not state["working"]:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(state["images"], [])
        self.assertIn("Rohan", state["messages"][-1]["content"]["errors"][0])

    async def test_a_hidden_video_is_kept_from_the_directors_job_tools(self):
        chat = await self.hidden_on()
        await self.avatar(chat)
        self.atlas.reply = lambda body: json.dumps({"segments": [{"prompt": "<Picture 1> dances.", "pictures": [1]}]})
        response = await self.shoot(chat, kind="video")
        self.assertEqual(response.status_code, 201, response.text)
        job = response.json()["job"]["id"]
        listed = (await self.http.get(f"/v1/agent/sessions/{chat}/hidden-shots")).json()
        self.assertEqual([j["id"] for j in listed["videos"]], [job])
        jobs = await self.agent._call_mcp("list_jobs", {"limit": 50})
        self.assertIn(job, [j["id"] for j in jobs["jobs"]])
        self.assertNotIn(job, [j["id"] for j in self.agent._without_hidden_shots("list_jobs", jobs)["jobs"]])
        self.assertTrue(self.agent._without_hidden_shots("get_job", {"id": job}).get("_error"))
        self.assertEqual(self.agent.store.messages(chat), [])


class AgentApi(AgentHarness):
    async def test_planner_models_and_model_choice(self):
        options = (await self.http.get("/v1/options")).json()
        self.assertEqual([m["id"] for m in options["planner_models"]],
                         ["xai/grok-4.6", "xai/grok-4.3", "deepseek-ai/deepseek-v4.1-flash"])
        self.assertTrue(options["planner_models"][0]["vision"])
        # Both chains put v4.1-flash right after v4-pro, so with no v4-pro here they land on flash, not grok --
        # and for the planner flash is also the first one that can read reference photos.
        self.assertEqual((options["default_planner_model"], options["default_agent_model"]),
                         ("deepseek-ai/deepseek-v4.1-flash", "deepseek-ai/deepseek-v4.1-flash"))
        self.assertEqual(options["model_chains"]["planner"],
                         "deepseek/deepseek-v4-pro, deepseek/deepseek-v4.1-flash, xai/grok-4.6, xai/grok-4.3",
                         "the configured chain is returned beside the resolved id, because that is what the field holds")
        await self.planner_system_message({"story": "A walk", "model": "xai/grok-4.6"})
        planner_calls = [r for r in self.atlas.requests if "BRIEF:" in json.dumps(r["messages"][-1]["content"])]
        self.assertEqual(planner_calls[0]["model"], "xai/grok-4.6",
                         "the planner call goes to the provider the settings name, with the model asked for first")
        self.assertTrue(all(c["model"] in {"xai/grok-4.6", "xai/grok-4.3", "deepseek-ai/deepseek-v4.1-flash"}
                            for c in planner_calls[1:]), "when it fails, the configured chain backs it up")
        listed = (await self.http.get("/v1/agent/models")).json()
        self.assertTrue(listed["configured"])

    async def test_autonomous_render_turn(self):
        uploaded = await self.http.post("/v1/assets", files={"files": ("face.png", PNG, "image/png")})
        asset = uploaded.json()["assets"][0]["id"]

        def reply(body):
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Checking the server.", "actions": [
                    {"tool": "rename_chat", "args": {"title": "Chai ad"}}, {"tool": "list_options", "args": {}}]})
            if turn == 1:
                return json.dumps({"say": "Rendering a preview.", "actions": [{"tool": "render_film", "args": {
                    "references": [{"asset_id": asset, "role": "picture"}],
                    "script": "duration: 5\n<Picture 1> pours chai.", "settings": {"megapixels": 0.4}}}]})
            if turn == 2:
                return json.dumps({"say": "Waiting.", "actions": [{"tool": "wait_for_job", "args": {"job_id": tool_result(body, "render_film")["id"]}}]})
            return json.dumps({"say": f"Done: {tool_result(body, 'wait_for_job')['video_url']}", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat(persona="Bollywood ad-film director", model="xai/grok-4.6")
        sent = await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Make a chai ad preview", "attachments": [asset]})
        self.assertEqual(sent.status_code, 202, sent.text)
        view = await self.settle(chat)

        session, messages = view["session"], view["messages"]
        self.assertEqual((session["status"], session["title"]), ("idle", "Chai ad"))
        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "tool", "tool", "assistant", "tool", "assistant", "tool", "assistant"])
        render = next(m for m in messages if m["role"] == "tool" and m["content"]["tool"] == "render_film")
        self.assertTrue(render["content"]["ok"] and render["content"]["job_id"])
        self.assertEqual(self.fake.prompts[render["content"]["job_id"]] is not None, True)
        final = messages[-1]["content"]
        self.assertTrue(final["done"] and "/v1/jobs/" in final["say"] and "sig=" in final["say"])
        self.assertEqual(session["usage"]["steps"], 4)
        self.assertGreater(session["usage"]["cost_usd"], 0)

        # The attached picture is looked at first (a vision call whose content is a list of parts); then the director.
        first = next(r for r in self.atlas.requests if isinstance(r["messages"][0]["content"], str))
        self.assertEqual(first["model"], "deepseek-ai/deepseek-v4.1-flash", "the shipped chain's fallback past v4-pro")
        system = first["messages"][0]["content"]
        self.assertIn("Bollywood ad-film director", system)
        for tool in ("render_film", "plan_film", "list_options", "wait_for_job"):
            self.assertIn(f"- {tool}:", system)
        self.assertIn(f"Attached assets:\n- {asset} (image: face.png)", last_user(first))

        later = (await self.http.get(f"/v1/agent/sessions/{chat}", params={"after": messages[-2]["id"]})).json()
        self.assertEqual(len(later["messages"]), 1)
        self.assertFalse(later["has_older"], "a forward poll is not a page, so there is nothing to page back to")

        # Studio opens a chat on its last page and walks backwards as the reader scrolls up, rather than
        # building the whole transcript at once. Paging must hand back the same messages in the same order.
        last = (await self.http.get(f"/v1/agent/sessions/{chat}", params={"limit": 2})).json()
        self.assertEqual([m["id"] for m in last["messages"]], [m["id"] for m in messages[-2:]],
                         "limit gives the newest, still oldest-first")
        self.assertTrue(last["has_older"], "and says there is more above it")
        older = (await self.http.get(f"/v1/agent/sessions/{chat}",
                                     params={"before": last["messages"][0]["id"], "limit": 2})).json()
        self.assertEqual([m["id"] for m in older["messages"]], [m["id"] for m in messages[-4:-2]],
                         "the page above it, with nothing skipped and nothing repeated")
        whole = (await self.http.get(f"/v1/agent/sessions/{chat}",
                                     params={"limit": len(messages) + 10})).json()
        self.assertEqual([m["id"] for m in whole["messages"]], [m["id"] for m in messages])
        self.assertFalse(whole["has_older"], "asking for more than exists reaches the start of the chat")

    async def test_agent_sees_loras_with_a_large_model_catalogue(self):
        # Atlas lists 100+ models with pricing; the LoRA list must still reach the agent.
        big = [{**MODELS[0], "id": f"vendor/chat-model-{n}", "name": f"Vendor: Chat model {n} with a long descriptive name"} for n in range(150)]
        self.atlas.model_list = MODELS + big
        self.fake.model_files["loras"].append("extra/style-alpha-minimax-h3.safetensors")

        def reply(body):
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Checking LoRAs.", "actions": [{"tool": "list_options", "args": {}}, {"tool": "list_loras", "args": {}}]})
            return json.dumps({"say": "ok", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Which LoRAs can you use?"})
        await self.settle(chat)
        last = last_user(self.atlas.requests[-1])
        for tool in ("list_options", "list_loras"):
            self.assertIn("extra/style-alpha-minimax-h3.safetensors", tool_result_text(last, tool), tool)
        self.assertIn("- list_loras:", self.atlas.requests[0]["messages"][0]["content"])

    async def test_persona_picture_becomes_the_chat_avatar(self):
        agent_module.WAIT_POLL_SECONDS = 0.05

        def reply(body):
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Ek second, apni photo bana rahi hoon.", "actions": [{"tool": "generate_image", "args": {
                    "prompt": "Portrait of Maya, a warm 45-year-old Indian woman, soft window light"}}]})
            if turn == 1:
                asset = tool_result(body, "generate_image")["assets"][0]["id"]
                return json.dumps({"say": "", "actions": [{"tool": "set_avatar", "args": {"asset_id": asset}}]})
            return json.dumps({"say": "Yeh main hoon.", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat(persona="You are Maya, a warm, witty Delhi fashion stylist.")
        other = await self.new_chat(persona="A Bollywood ad-film director")
        listed = {s["id"]: s for s in (await self.http.get("/v1/agent/sessions")).json()["sessions"]}
        self.assertEqual((listed[chat]["persona_name"], listed[chat]["avatar_url"]), ("Maya", None))
        self.assertEqual(listed[other]["persona_name"], "")

        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Apni photo dikhao"})
        view = await self.settle(chat)
        session = view["session"]
        avatar = next(m for m in view["messages"] if m["role"] == "tool" and m["content"]["tool"] == "set_avatar")["content"]
        self.assertTrue(avatar["ok"], avatar)
        generated = next(m for m in view["messages"] if m["role"] == "tool" and m["content"]["tool"] == "generate_image")["content"]
        self.assertEqual(session["avatar_asset_id"], generated["result"]["assets"][0]["id"])
        self.assertEqual(session["persona_name"], "Maya")
        async with httpx.AsyncClient() as browser:
            self.assertEqual((await browser.get(session["avatar_url"])).status_code, 200)

        first_system = self.atlas.requests[0]["messages"][0]["content"]
        self.assertIn("Your name in this chat: Maya.", first_system)
        self.assertIn("You have no avatar yet", first_system)
        self.assertIn("- set_avatar:", first_system)
        last_system = self.atlas.requests[-1]["messages"][0]["content"]
        self.assertIn(f"Your avatar (a picture of you): asset {session['avatar_asset_id']}", last_system)
        self.assertEqual((await self.http.get(f"/v1/agent/sessions/{other}")).json()["session"]["avatar_url"], None, "per chat")

        renamed = (await self.http.patch(f"/v1/agent/sessions/{chat}", json={"name": "Maya Ji"})).json()
        self.assertEqual(renamed["persona_name"], "Maya Ji")
        audio = (await self.http.post("/v1/assets", files={"files": ("beat.mp3", b"ID3" + b"1" * 64, "audio/mpeg")})).json()["assets"][0]["id"]
        self.assertEqual((await self.http.patch(f"/v1/agent/sessions/{chat}", json={"avatar_asset_id": audio})).status_code, 422)
        cleared = (await self.http.patch(f"/v1/agent/sessions/{chat}", json={"avatar_asset_id": ""})).json()
        self.assertEqual((cleared["avatar_url"], cleared["persona_name"]), (None, "Maya Ji"))

    async def test_group_chat_cast_lines_and_avatars(self):
        agent_module.WAIT_POLL_SECONDS = 0.05
        cast = [{"persona": "You are Maya, a warm Delhi stylist."}, {"name": "Riya", "persona": "Maya's sarcastic Mumbai friend."}]
        bad = [
            [{"persona": "A stylist"}, {"name": "Riya", "persona": "x"}],  # first has no name
            [{"name": "Riya", "persona": "a"}, {"name": "riya", "persona": "b"}],  # same name
            [{"name": f"P{n}", "persona": "x"} for n in range(5)],  # too many
        ]
        for members in bad:
            self.assertEqual((await self.http.post("/v1/agent/sessions", json={"cast": members})).status_code, 422, members)

        def reply(body):
            turn = assistant_turns(body)
            if turn == 0:
                chatter = [{"speaker": "Maya" if n % 2 == 0 else "Riya", "say": f"line {n}"} for n in range(10)]
                return json.dumps({"lines": chatter, "actions": [
                    {"tool": "generate_image", "by": "Riya", "args": {"prompt": "Portrait of Riya"}}]})
            if turn == 1:
                asset = tool_result(body, "generate_image")["assets"][0]["id"]
                return json.dumps({"lines": [], "actions": [{"tool": "set_avatar", "by": "Riya", "args": {"asset_id": asset, "speaker": "Riya"}},
                                                           {"tool": "set_persona", "args": {"speaker": "Zoya", "persona": "A shy poet."}}]})
            return json.dumps({"lines": [{"speaker": "Riya", "say": "Yeh main hoon."}], "actions": [], "done": True})

        self.atlas.reply = reply
        response = await self.http.post("/v1/agent/sessions", json={"cast": cast})
        self.assertEqual(response.status_code, 201, response.text)
        chat = response.json()
        self.assertEqual([m["display_name"] for m in chat["cast"]], ["Maya", "Riya"])
        self.assertEqual((chat["persona_name"], chat["persona"]), ("Maya", cast[0]["persona"]))

        await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "@Riya apni photo dikhao"})
        view = await self.settle(chat["id"])
        first = next(m for m in view["messages"] if m["role"] == "assistant")["content"]
        self.assertEqual(len(first["lines"]), 8, "capped at 8 lines")
        self.assertEqual(first["actions"][0]["by"], "Riya")
        self.assertTrue(first["say"].startswith("Maya: line 0"))
        members = {m["display_name"]: m for m in view["session"]["cast"]}
        self.assertEqual(list(members), ["Maya", "Riya", "Zoya"], "set_persona with a new speaker adds a character")
        self.assertTrue(members["Riya"]["avatar_url"] and members["Riya"]["avatar_asset_id"])
        self.assertIsNone(members["Maya"]["avatar_url"])

        system = self.atlas.requests[0]["messages"][0]["content"]
        self.assertIn("You voice a cast of 2 characters: Maya, Riya", system)
        self.assertIn("At most 8 lines per reply", system)
        self.assertIn(f"Avatar: asset {members['Riya']['avatar_asset_id']}", self.atlas.requests[-1]["messages"][0]["content"])

        self.atlas.reply = lambda body: json.dumps({"lines": [], "actions": [{"tool": "remove_character", "args": {"speaker": "zoya"}}], "done": False}) \
            if assistant_turns(body) == 3 else json.dumps({"lines": [{"speaker": "Maya", "say": "Bye Zoya"}], "actions": [], "done": True})
        await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "Zoya ko hatao"})
        view = await self.settle(chat["id"])
        self.assertEqual([m["display_name"] for m in view["session"]["cast"]], ["Maya", "Riya"])

        edited = (await self.http.patch(f"/v1/agent/sessions/{chat['id']}", json={"persona": "You are Maya, now a film director."})).json()
        self.assertEqual((edited["cast"][0]["persona"], edited["cast"][1]["display_name"]), ("You are Maya, now a film director.", "Riya"))

    async def test_adaptive_personas_grow(self):
        cast = [{"name": "Maya", "persona": "stylist"}, {"name": "Riya", "persona": "director"}]
        grow = {"lines": [{"speaker": "Maya", "say": "Noted!"}], "actions": [], "done": True,
                "grow": [{"speaker": "Maya", "note": "Calls the user 'boss' now."}, {"speaker": "Riya", "note": "Warming up to Maya."},
                         {"speaker": "Nobody", "note": "ignored"}]}
        self.atlas.reply = lambda body: json.dumps(grow)
        chat = (await self.http.post("/v1/agent/sessions", json={"cast": cast})).json()
        self.assertFalse(chat["adaptive"])
        await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "hi"})
        view = await self.settle(chat["id"])
        self.assertEqual([m["growth"] for m in view["session"]["cast"]], [[], []], "no growth while adaptive is off")
        self.assertNotIn("ADAPTIVE PERSONA", self.atlas.requests[-1]["messages"][0]["content"])

        chat = (await self.http.patch(f"/v1/agent/sessions/{chat['id']}", json={"adaptive": True})).json()
        self.assertTrue(chat["adaptive"])
        await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "call me boss"})
        view = await self.settle(chat["id"])
        self.assertIn("ADAPTIVE PERSONA", self.atlas.requests[-1]["messages"][0]["content"])
        members = {m["display_name"]: m for m in view["session"]["cast"]}
        self.assertEqual(members["Maya"]["growth"], ["Calls the user 'boss' now."])
        self.assertEqual(members["Riya"]["growth"], ["Warming up to Maya."])
        notes = [m["content"] for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") == "grow"]
        self.assertEqual([(n["speaker"], n["text"]) for n in notes], [("Maya", "Calls the user 'boss' now."), ("Riya", "Warming up to Maya.")])

        await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "again"})
        view = await self.settle(chat["id"])
        self.assertEqual(view["session"]["cast"][0]["growth"], ["Calls the user 'boss' now."], "repeats are not stored twice")
        # Growth reaches the model in the CHARACTER STATE block, not the system prompt: it changes almost every
        # turn, and inside the prompt it would invalidate the provider's cache for the whole instruction block.
        sent = self.atlas.requests[-1]["messages"]
        self.assertIn("Calls the user 'boss' now.", "\n".join(m["content"] for m in sent if m["role"] == "system"))
        self.assertNotIn("Calls the user 'boss' now.", sent[0]["content"],
                         "the cacheable prefix must not carry anything that changes turn to turn")

        # editing a persona keeps growth; growth [] resets it
        edited = view["session"]["cast"]
        kept = (await self.http.patch(f"/v1/agent/sessions/{chat['id']}", json={"cast": [
            {"id": edited[0]["id"], "name": "Maya", "persona": "stylist, now a director"},
            {"id": edited[1]["id"], "name": "Riya", "persona": "director", "growth": []}]})).json()
        self.assertEqual([m["growth"] for m in kept["cast"]], [["Calls the user 'boss' now."], []])

        # at 8 notes the model folds them into a few; a failed or empty merge keeps them
        counter = iter(range(100))

        def merging(body):
            if body["messages"][0]["content"].startswith("You keep a character's memory"):
                self.assertIn("- Riya note 0", body["messages"][1]["content"])
                return json.dumps({"notes": ["Feels sidelined by the user.", "Softening towards Maya.", "", "x", "y", "z"]})
            return json.dumps({"lines": [{"speaker": "Riya", "say": "hm"}], "actions": [], "done": True,
                               "grow": [{"speaker": "Riya", "note": f"Riya note {next(counter)}"}]})
        self.atlas.reply = merging
        for _ in range(8):
            await self.http.post(f"/v1/agent/sessions/{chat['id']}/messages", json={"text": "next"})
            view = await self.settle(chat["id"])
        riya = view["session"]["cast"][1]["growth"]
        self.assertEqual(riya, ["Feels sidelined by the user.", "Softening towards Maya.", "x", "y"], "merged at 8 into at most 4")
        merges = [m for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") == "grow-merge"]
        self.assertEqual(len(merges), 1)
        self.assertEqual(view["session"]["cast"][0]["growth"], ["Calls the user 'boss' now."], "other characters untouched")
        self.assertIn("not what happened", self.atlas.requests[-2]["messages"][0]["content"])

        solo = await self.new_chat(persona="You are Maya.")
        await self.http.patch(f"/v1/agent/sessions/{solo}", json={"adaptive": True})
        self.atlas.reply = lambda body: json.dumps({"say": "ok", "actions": [], "done": True, "grow": [{"note": "Prefers Hinglish."}]})
        await self.http.post(f"/v1/agent/sessions/{solo}/messages", json={"text": "hinglish please"})
        view = await self.settle(solo)
        self.assertEqual(view["session"]["cast"][0]["growth"], ["Prefers Hinglish."])
        self.assertEqual(view["session"]["persona"], "You are Maya.")
        await self.http.post(f"/v1/agent/sessions/{solo}/messages", json={"text": "next"})
        await self.settle(solo)
        systems = [m["content"] for m in self.atlas.requests[-1]["messages"] if m["role"] == "system"]
        self.assertIn("you have grown in this chat so far", "\n".join(systems),
                      "a single persona's growth still reaches the model, in the CHARACTER STATE block")
        self.assertNotIn("you have grown in this chat so far", systems[0],
                         "but not in the prefix that is meant to be identical between calls")

    async def test_let_them_talk(self):
        cast = [{"name": "Maya", "persona": "stylist"}, {"name": "Riya", "persona": "director"}, {"name": "Zoya", "persona": "poet"}]
        chat = (await self.http.post("/v1/agent/sessions", json={"cast": cast})).json()["id"]
        solo = await self.new_chat(persona="You are Maya.")
        self.assertEqual((await self.http.post(f"/v1/agent/sessions/{solo}/talk", json={"rounds": 3})).status_code, 422)
        self.assertEqual((await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 11})).status_code, 422)
        script = iter([("Maya", "Riya, yeh lehenga dekho!"), ("Riya", "Maroon phir se? Zoya, tum batao."),
                       ("Zoya", "Mujhe toh pasand hai."), ("Maya", "Dekha?"), ("Riya", "Theek hai, jeet gayi tum.")])
        speakers = []

        def reply(body):
            who = speaking_character(body)
            speakers.append(who)
            expected, say = next(script)
            self.assertEqual(who, expected, "the named character speaks next, else whoever waited longest")
            return json.dumps({"say": say, "to": "all", "pause": len(speakers) == 5})

        self.atlas.reply = reply
        started = await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 6})
        self.assertEqual(started.status_code, 202, started.text)
        view = await self.settle(chat)
        self.assertEqual(speakers, ["Maya", "Riya", "Zoya", "Maya", "Riya"], "stops when someone pauses")
        talks = [m["content"] for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") == "talk"]
        self.assertEqual([(n["round"], n["of"]) for n in talks], [(1, 6), (2, 6)], "a round is one turn each")
        lines = [m["content"]["lines"][0] for m in view["messages"] if m["role"] == "assistant"]
        self.assertEqual(lines[1], {"speaker": "Riya", "say": "Maroon phir se? Zoya, tum batao.", "to": "all"})
        last = self.atlas.requests[-1]["messages"]
        self.assertNotIn("You are Hawk", last[0]["content"], "a character turn has no director prompt")
        self.assertNotIn("render_film", last[0]["content"], "and no tool catalogue")
        self.assertIn("Maya: Dekha?", last[1]["content"], "the conversation is the middle message")
        # Who is speaking is the last message, below the conversation: the rules above it are identical for
        # every character in the chat, which is what lets two characters share a cached prefix at all.
        self.assertEqual(speaking_character(self.atlas.requests[-1]), "Riya")
        self.assertIn("It is your turn, Riya", last[-1]["content"])
        self.assertEqual(last[-1]["role"], "system")
        self.assertEqual(view["session"]["status"], "idle")

    async def test_setting_up_a_cast_in_a_fresh_chat(self):
        # What models do when asked to "set them as personas": one set_persona per character with speaker.
        def reply(body):
            if assistant_turns(body) == 0:
                return json.dumps({"say": "", "actions": [
                    {"tool": "set_persona", "args": {"speaker": "Nisha", "name": "Nisha", "persona": "You are Nisha, 45."}},
                    {"tool": "set_persona", "args": {"speaker": "Sonia", "name": "Sonia Mausi", "persona": "You are Sonia, 35."}},
                    {"tool": "set_persona", "args": {"speaker": "Ananya", "name": "Ananya", "persona": "You are Ananya, 19."}},
                    {"tool": "set_avatar", "args": {"speaker": "Sonia", "asset_id": ""}},
                    {"tool": "set_persona", "args": {"name": "Ananya", "persona": "You are Ananya, 19, a college student."}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "set them as personas"})
        view = await self.settle(chat)
        tools = [m["content"] for m in view["messages"] if m["role"] == "tool"]
        self.assertTrue(all(t["ok"] for t in tools), [t.get("error") for t in tools])
        cast = view["session"]["cast"]
        self.assertEqual([m["display_name"] for m in cast], ["Nisha", "Sonia Mausi", "Ananya"], "no unnamed character 1 left over")
        self.assertEqual(cast[2]["persona"], "You are Ananya, 19, a college student.", "name without speaker edits that character, not the lead")
        self.assertEqual(cast[0]["persona"], "You are Nisha, 45.")

    async def test_talk_goes_on_until_everyone_has_spoken(self):
        cast = [{"name": "Nisha", "persona": "a"}, {"name": "Sonia Mausi", "persona": "b"}, {"name": "Ananya", "persona": "c"}]
        chat = (await self.http.post("/v1/agent/sessions", json={"cast": cast})).json()["id"]
        spoken = []

        def reply(body):
            # First name only: "Sonia Mausi" is chosen by being named as "Sonia", which is the point here.
            who = (speaking_character(body) or "").split()[0]
            spoken.append(who)
            say = {"Nisha": "Ananya, tum batao.", "Ananya": "Sonia ka gym body alag hai, beta decide karo.", "Sonia": "Main hi jeetungi."}[who]
            return json.dumps({"say": say, "to": "all", "pause": True})  # every turn tries to hand back to the user

        self.atlas.reply = reply
        await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 5})
        await self.settle(chat)
        self.assertEqual(spoken, ["Nisha", "Ananya", "Sonia"], "Sonia (Sonia Mausi) is named, and a pause counts once all have spoken")

    async def test_join_while_they_talk(self):
        cast = [{"name": "Maya", "persona": "stylist"}, {"name": "Riya", "persona": "director"}]
        chat = (await self.http.post("/v1/agent/sessions", json={"cast": cast})).json()["id"]

        def reply(body):
            last = last_user(body)
            if "USER: Main bhi hoon" in last:
                return json.dumps({"lines": [{"speaker": "Riya", "say": "Aao aao!"}], "actions": [], "done": True})
            return json.dumps({"say": "chit chat", "to": "all"})

        self.atlas.reply, self.atlas.delay = reply, 0.3
        await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 10})
        await asyncio.sleep(0.5)
        talking = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()["session"]
        self.assertTrue(talking["talking"] and talking["status"] == "running")
        joined = await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Main bhi hoon"})
        self.assertEqual(joined.status_code, 202, joined.text)
        view = await self.settle(chat)
        notes = [m["content"]["text"] for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") != "talk"]
        self.assertIn("You joined in.", notes)
        rounds = [m for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") == "talk"]
        self.assertLess(len(rounds), 10)
        self.assertEqual(view["messages"][-1]["content"]["lines"][0]["say"], "Aao aao!")
        self.assertFalse(view["session"]["talking"])

    async def test_characters_feel_privately_make_things_whisper_and_remember(self):
        cast = [{"name": "Maya", "persona": "stylist"}, {"name": "Riya", "persona": "director"}]
        chat = (await self.http.post("/v1/agent/sessions", json={"cast": cast, "adaptive": True, "whispers": True})).json()
        self.assertTrue(chat["whispers"])
        chat = chat["id"]
        prompts = {}
        turns = iter([
            ("Maya", {"say": "Riya, you always pick for me.", "to": "Riya",
                      "grow": [{"about": "Riya", "note": "Tired of Riya deciding everything."}, {"about": "user", "note": "Trusts the user's eye."}]}),
            ("Riya", {"say": "Fine, let's see you in emerald then.", "to": "Maya", "make": "A photo of Maya in an emerald lehenga at a sangeet"}),
            ("Maya", {"say": "Okay... I actually love it.", "to": "all", "pause": True}),
        ])

        def reply(body):
            system = body["messages"][0]["content"]
            character = speaking_character(body)
            if character:
                who, turn = next(turns)
                self.assertEqual(character, who)
                prompts.setdefault(who, []).append(body["messages"])
                return json.dumps(turn)
            if system.startswith("You are Hawk"):
                last = last_user(body)
                if "STAGE DIRECTION" in last and "TOOL RESULT" not in last:
                    return json.dumps({"say": "", "actions": [{"tool": "generate_image", "by": "Riya", "args": {"prompt": "Maya in emerald"}}]})
                if "whispering privately to Maya" in last:
                    return json.dumps({"lines": [{"speaker": "Maya", "say": "Shh, secret safe."}], "actions": [], "done": True})
                return json.dumps({"lines": [{"speaker": "Riya", "say": "Yeh lo!"}], "actions": [], "done": True})
            return "MEMORY: I remember everything important."

        self.atlas.reply = reply
        await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 3, "makes": 1})
        view = await self.settle(chat)
        members = {m["display_name"]: m for m in view["session"]["cast"]}
        riya_id = members["Riya"]["id"]
        self.assertEqual(members["Maya"]["feelings"], {riya_id: ["Tired of Riya deciding everything."], "user": ["Trusts the user's eye."]})
        self.assertEqual({v["about"] for v in members["Maya"]["feelings_view"]}, {"Riya", "the user"})
        grows = [m["content"] for m in view["messages"] if m["role"] == "note" and m["content"].get("kind") == "grow"]
        self.assertEqual([(g["speaker"], g.get("about")) for g in grows], [("Maya", "Riya"), ("Maya", "the user")])

        # The whole prompt, not one message of it: a privacy check that looked at a single index would pass
        # simply because the private block had moved somewhere else.
        whole = lambda msgs: "\n".join(str(m["content"]) for m in msgs)
        self.assertNotIn("Tired of Riya", whole(prompts["Riya"][0]), "Maya's feelings are private to Maya")
        self.assertIn("Tired of Riya", whole(prompts["Maya"][1]), "Maya keeps her own feelings")

        kinds = [(m["role"], m["content"].get("kind") or m["content"].get("tool")) for m in view["messages"] if m["role"] in ("note", "tool")]
        self.assertIn(("note", "make"), kinds)
        self.assertIn(("tool", "generate_image"), kinds, "the director made what Riya asked for")
        self.assertIn("[generate_image: images", prompts["Maya"][1][1]["content"], "and Maya saw it before her next line")

        # whispers: only Maya hears it, and her answer is private too
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "@Maya Riya ko mat batana, emerald best hai"})
        view = await self.settle(chat)
        whisper = [m for m in view["messages"] if m["role"] == "user"][-1]["content"]
        self.assertEqual(whisper["private_to"], members["Maya"]["id"])
        self.assertEqual(view["messages"][-1]["content"]["private_to"], members["Maya"]["id"])
        turns = iter([("Riya", {"say": "Maya, final answer?", "to": "Maya"}), ("Maya", {"say": "Trust me on this one.", "to": "Riya", "pause": True})])
        prompts.clear()
        await self.http.post(f"/v1/agent/sessions/{chat}/talk", json={"rounds": 1})
        await self.settle(chat)
        self.assertIn("whispering only to you", prompts["Maya"][0][1]["content"])
        self.assertNotIn("emerald best hai", prompts["Riya"][0][1]["content"], "Riya never hears the whisper")
        self.assertNotIn("secret safe", prompts["Riya"][0][1]["content"])

        # each character's memory is its own, condensed by the cheap model; Compact does all of them
        compacted = (await self.http.post(f"/v1/agent/sessions/{chat}/compact")).json()
        self.assertEqual(sorted(compacted["memories"]), ["Maya", "Riya"])
        members = {m["display_name"]: m for m in compacted["session"]["cast"]}
        self.assertTrue(members["Maya"]["memory"].startswith("MEMORY"))
        memory_calls = [r for r in self.atlas.requests if r["messages"][0]["content"].startswith("You are Riya. Write your own memory")]
        self.assertEqual(memory_calls[-1]["model"], "deepseek-ai/deepseek-v4.1-flash")
        self.assertNotIn("emerald best hai", memory_calls[-1]["messages"][1]["content"], "Riya's memory has no whisper either")

    async def test_image_model_routing(self):
        seedream = (await self.http.post("/v1/images", json={"prompt": "A chai stall at dusk", "model": "seedream", "n": 2, "size": "2048x2048"})).json()
        self.assertEqual((seedream["model"], len(seedream["assets"])), ("bytedance/seedream-v5.0-pro/text-to-image", 2))
        big = self.atlas.image_requests[-2:]
        self.assertEqual([(r["size"], "n" in r) for r in big], [("2048*2048", False)] * 2, "Pro makes one image per request")
        self.assertEqual(seedream["cost_usd"], 0.144, "2048x2048 is the 2K tier")
        cheap = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream"})).json()
        self.assertEqual((self.atlas.image_requests[-1]["size"], cheap["cost_usd"]), ("1328*1776", 0.036), "default: 1.5K tier, portrait")
        await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream", "size": "1024x1024"})
        self.assertEqual(self.atlas.image_requests[-1]["size"], "1536*1536", "same price, the larger 1.5K preset")
        wide = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream", "size": "1600x896"})).json()
        self.assertEqual(self.atlas.image_requests[-1]["size"], "2048*1152")
        self.assertIn("nearest preset", wide["note"])
        lite = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream-lite", "size": "1024x1536"})).json()
        self.assertEqual((lite["model"], self.atlas.image_requests[-1]["size"], lite["cost_usd"]), ("bytedance/seedream-v5.0-lite", "1664*2496", 0.032))
        base = seedream["assets"][0]["id"]
        switched = (await self.http.post("/v1/images", json={"prompt": "Same stall in rain", "model": "turbo", "reference_asset_ids": [base]})).json()
        self.assertEqual(switched["model"], "bytedance/seedream-v5.0-pro/edit")
        self.assertIn("can't use reference images", switched["note"])
        lite_edit = (await self.http.post("/v1/images", json={"prompt": "Same stall in rain", "model": "seedream-lite", "reference_asset_ids": [base]})).json()
        self.assertEqual(lite_edit["model"], "bytedance/seedream-v5.0-lite/edit")
        # Flash is one flat price at every size, so a sheet can take its biggest preset for the same $0.018
        flash = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream-flash", "size": "1584x2816"})).json()
        self.assertEqual((flash["model"], self.atlas.image_requests[-1]["size"], flash["cost_usd"]),
                         ("bytedance/seedream-v5.0-flash/text-to-image", "1584*2816", 0.018))
        wide_flash = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "model": "flash", "size": "3136x1344"})).json()
        self.assertEqual((self.atlas.image_requests[-1]["size"], wide_flash["cost_usd"]), ("3136*1344", 0.018), "3K costs no more")
        flash_edit = (await self.http.post("/v1/images", json={"prompt": "Same stall in rain", "engine": "seedream-flash", "reference_asset_ids": [base]})).json()
        self.assertEqual(flash_edit["model"], "bytedance/seedream-v5.0-flash/edit")
        v55 = (await self.http.post("/v1/images", json={"prompt": "A chai stall", "engine": "seedream-5.5", "size": "1024x1536", "seed": 3})).json()
        sent = self.atlas.image_requests[-1]
        self.assertEqual((v55["model"], sent["size"], v55["cost_usd"], "seed" in sent),
                         ("bytedance/seedream-v5.5/text-to-image", "1664*2496", 0.0245, False), "2K tier, no seed")
        await self.http.post("/v1/images", json={"prompt": "A chai stall", "model": "seedream-5.5", "size": "3840x2160"})
        self.assertEqual(self.atlas.image_requests[-1]["size"], "3840*2160", "above 4.5 MP takes the 3K preset")
        v55_edit = (await self.http.post("/v1/images", json={"prompt": "Same stall in rain", "engine": "seedream-5.5", "reference_asset_ids": [base]})).json()
        sent = self.atlas.image_requests[-1]
        self.assertEqual((v55_edit["model"], v55_edit["cost_usd"], "images" in sent, len(sent["reference_images"])),
                         ("bytedance/seedream-v5.5/edit", 0.0301, False, 1))
        seeded = (await self.http.post("/v1/images", json={"prompt": "Lamp", "n": 2, "seed": 7})).json()
        self.assertEqual(sorted(r["seed"] for r in self.atlas.image_requests[-2:]), [7, 8])
        self.assertEqual((seeded["model"], self.atlas.image_requests[-1]["size"]), ("z-image/turbo", "1024*1536"))
        too_big = await self.http.post("/v1/images", json={"prompt": "Lamp", "size": "4096x4096", "engine": "turbo"})
        self.assertEqual(too_big.status_code, 422)

    async def test_the_engine_order_is_a_setting(self):
        view = (await self.http.get("/v1/images/engines")).json()
        self.assertEqual([r["engine"] for r in view["generate"] if r["enabled"]],
                         ["qwen21", "krea2", "zimage", "turbo", "seedream"])
        self.assertEqual([r["engine"] for r in view["edit"] if r["enabled"]], ["qwen21", "krea2", "seedream"])
        self.assertEqual(view["busy"]["mode"], "fall_through", "unchanged until the user says otherwise")

        # the agent reads the live order from image_options, so an edited prompt can't leave it stale
        options = (await self.http.get("/v1/images/options")).json()
        # would_use is what will actually run, not just the first enabled rung: no local engine is
        # installed in this fixture, so the walk reaches the cheapest paid one
        self.assertEqual(options["would_use"]["generate"], "turbo")
        ready = [r["engine"] for r in options["generate_ladder"] if r["ready"] and r["enabled"]]
        self.assertEqual(ready, ["turbo", "seedream"], "the disabled lite engine is ready but not in play")
        self.assertEqual([r["engine"] for r in options["generate_ladder"] if r["enabled"]],
                         ["qwen21", "krea2", "zimage", "turbo", "seedream"])
        self.assertEqual([r["cost_usd"] for r in options["generate_ladder"] if r["engine"] == "turbo"], [0.01])

        # put Seedream first and the next image goes straight there, with no local attempt to skip past
        await self.http.put("/v1/images/engines", json={"generate": [{"engine": "seedream"}, {"engine": "krea2"}]})
        made = (await self.http.post("/v1/images", json={"prompt": "A chai stall"})).json()
        self.assertEqual(made["engine"], "seedream")
        self.assertNotIn("tried", made, "it was first, so nothing was skipped to reach it")
        self.assertEqual((await self.http.get("/v1/images/options")).json()["would_use"]["generate"], "seedream")
        gen = {r["engine"]: r for r in (await self.http.get("/v1/images/options")).json()["generate_ladder"]}
        self.assertEqual(gen["krea2"]["lora_family"], "krea2", "the dialog needs this to offer the right LoRAs")
        self.assertEqual(gen["seedream"]["lora_family"], "", "an Atlas engine takes none")

        # every engine is listed with whether it can actually run, so the UI can show them all honestly
        ladder = {r["engine"]: r for r in (await self.http.get("/v1/images/options")).json()["generate_ladder"]}
        self.assertEqual(ladder["qwen21"]["ready"], False, "its weights are not on this pod")
        self.assertIn("qwen_image_2.1", ladder["qwen21"]["why_not"], "say which file is missing")
        self.assertEqual(ladder["seedream"]["ready"], True)
        self.assertEqual(ladder["krea2"]["ready"], False, "Krea 2 is not installed in this fixture")
        self.assertIn("not on this pod", ladder["krea2"]["why_not"])

        # an engine that cannot do the job is named rather than quietly dropped
        bad = await self.http.put("/v1/images/engines", json={"edit": [{"engine": "zimage"}]})
        self.assertEqual(bad.status_code, 422)
        self.assertIn("Z-Image Turbo", bad.json()["error"])
        self.assertEqual([r["engine"] for r in (await self.http.get("/v1/images/engines")).json()["edit"] if r["enabled"]],
                         ["qwen21", "krea2", "seedream"], "a refused save changes nothing")

    async def test_inspect_image_then_upgrade_to_seedream(self):
        agent_module.WAIT_POLL_SECONDS = 0.05
        reviews = []

        def reply(body):
            first = body["messages"][0]["content"]
            if isinstance(first, list):  # the inspect_image vision call
                reviews.append(body)
                ids = [part["text"].split()[-1].rstrip(":") for part in first if part["type"] == "text" and part["text"].startswith("Image asset_id")]
                return json.dumps({"images": [{"asset_id": i, "score": 4, "issues": ["six fingers"], "verdict": "retry"} for i in ids],
                                   "best": ids[0], "advice": "Switch to seedream for cleaner hands."})
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Drafting with turbo.", "actions": [{"tool": "generate_image", "args": {"prompt": "Portrait of Maya", "n": 2}}]})
            if turn == 1:
                ids = [a["id"] for a in tool_result(body, "generate_image")["assets"]]
                return json.dumps({"say": "", "actions": [{"tool": "inspect_image", "args": {"asset_ids": ids, "brief": "Portrait of Maya, natural hands"}}]})
            if turn == 2:
                advice = tool_result(body, "inspect_image")["advice"]
                model = "seedream" if "seedream" in advice else "turbo"
                return json.dumps({"say": "Upgrading.", "actions": [{"tool": "generate_image", "args": {"prompt": "Portrait of Maya, relaxed hands", "model": model}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        # this test is about stepping up an engine, not about being asked first; the gate has its own test
        await self.http.put("/v1/images/engines", json={"pick_takes": False})
        chat = await self.new_chat(persona="You are Maya.", model="xai/grok-4.6")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Apni photo banao"})
        view = await self.settle(chat)
        tools = [m["content"] for m in view["messages"] if m["role"] == "tool"]
        self.assertEqual([c["tool"] for c in tools], ["generate_image", "inspect_image", "generate_image"])
        self.assertTrue(all(c["ok"] for c in tools), tools)
        self.assertEqual((tools[0]["result"]["model"], tools[2]["result"]["model"]), ("z-image/turbo", "bytedance/seedream-v5.0-pro/text-to-image"))
        self.assertEqual(tools[1]["result"]["best"], tools[0]["result"]["assets"][0]["id"])
        parts = reviews[0]["messages"][0]["content"]
        self.assertEqual(sum(1 for p in parts if p["type"] == "image_url"), 2)
        self.assertTrue(parts[2]["image_url"]["url"].startswith("data:image/"))
        # The vision role is asked first: it is the model picked for looking, and much cheaper than a director.
        self.assertEqual(reviews[0]["model"], "xai/grok-4.3", "the vision role answers before the chat's model")
        self.assertIn("inspect_image", self.atlas.requests[0]["messages"][0]["content"])

    async def test_rejected_take_waits_for_the_user_to_choose(self):
        """A take inspection rejects is handed back with its thumbnails; nothing is generated until the user answers."""
        def reply(body):
            first = body["messages"][0]["content"]
            if isinstance(first, list):  # the inspect_image vision call
                ids = [p["text"].split()[-1].rstrip(":") for p in first if p["type"] == "text" and p["text"].startswith("Image asset_id")]
                return json.dumps({"images": [{"asset_id": i, "score": 3, "issues": ["six fingers"], "verdict": "retry"} for i in ids],
                                   "best": ids[0], "advice": "Sharper prompt."})
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Drafting.", "actions": [{"tool": "generate_image", "args": {"prompt": "Portrait"}}]})
            if turn == 1:
                ids = [a["id"] for a in tool_result(body, "generate_image")["assets"]]
                return json.dumps({"say": "", "actions": [{"tool": "inspect_image", "args": {"asset_ids": ids, "brief": "Portrait"}}]})
            # the model ignores the instruction and tries again anyway: the gate, not the prose, has to stop it
            return json.dumps({"say": "Retaking.", "actions": [{"tool": "generate_image", "args": {"prompt": "Portrait again"}}]})

        self.atlas.reply = reply
        chat = await self.new_chat(model="xai/grok-4.6")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Make a portrait"})
        view = await self.settle(chat)
        tools = [m["content"] for m in view["messages"] if m["role"] == "tool"]
        self.assertEqual([c["tool"] for c in tools], ["generate_image", "inspect_image", "generate_image"])
        choose = tools[1]["result"]["choose"]
        self.assertEqual([a["asset_id"] for a in choose["assets"]], [a["id"] for a in tools[0]["result"]["assets"]])
        self.assertTrue(all(a["thumb_url"] for a in choose["assets"]), "the user picks by looking, so every take needs a thumbnail")
        self.assertIn("keep", [o["id"] for o in choose["options"]])
        self.assertFalse(tools[2]["ok"], "the retake is refused while the choice is open")
        self.assertIn("has not chosen", tools[2]["error"])

        # answering re-opens it
        pending = [{"tool": "generate_image", "args": {"prompt": "Portrait, relaxed hands"}}]

        def after(_body):
            actions = [pending.pop()] if pending else []
            return json.dumps({"say": "Here it is.", "actions": actions, "done": not actions})

        self.atlas.reply = after
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Try again"})
        view = await self.settle(chat)
        last = [m["content"] for m in view["messages"] if m["role"] == "tool"][-1]
        self.assertTrue(last["ok"], last)
        self.assertEqual(last["tool"], "generate_image")

    async def test_inspect_falls_back_and_failed_takes_move_up_engines(self):
        files = self.fake.model_files
        files["diffusion_models"].append("krea2_turbo_fp8_scaled.safetensors")
        files["text_encoders"].append("qwen3vl_4b_fp8_scaled.safetensors")
        files["vae"] = ["qwen_image_vae.safetensors"]
        self.atlas.model_list = MODELS  # DEEPSEEK is in it; listing it twice would make its slug ambiguous
        self.atlas.fail_vision = {"deepseek-ai/deepseek-v4.1-flash"}  # e.g. refuses to review adult images
        reviewers = []

        def reply(body):
            first = body["messages"][0]["content"]
            if isinstance(first, list):
                reviewers.append(body["model"])
                ids = [part["text"].split()[-1].rstrip(":") for part in first if part["type"] == "text" and part["text"].startswith("Image asset_id")]
                return json.dumps({"images": [{"asset_id": f"media-attachment-0-{n}", "score": 4, "issues": ["bad hands"], "verdict": "retry"}
                                              for n, _ in enumerate(ids)],  # Grok sometimes echoes made-up ids
                                   "best": "media-attachment-0-0", "advice": "Retry with a sharper prompt."})
            turn = assistant_turns(body)
            if turn < 6 and turn % 2 == 0:
                return json.dumps({"say": "", "actions": [{"tool": "generate_image", "args": {"prompt": f"Portrait take {turn}", "engine": "auto"}}]})
            if turn < 6:
                ids = [a["id"] for a in tool_result(body, "generate_image")["assets"]]
                return json.dumps({"say": "", "actions": [{"tool": "inspect_image", "args": {"asset_ids": ids, "brief": "Portrait"}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        # this test is about the ladder mechanics, so let it spend and retake without asking; both gates have their own tests
        await self.http.put("/v1/images/engines", json={"confirm_paid": False, "pick_takes": False})
        chat = await self.new_chat(model="deepseek-ai/deepseek-v4.1-flash")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Apni photo banao"})
        view = await self.settle(chat)
        tools = [m["content"] for m in view["messages"] if m["role"] == "tool"]
        self.assertTrue(all(c["ok"] for c in tools), tools)
        made = [c["result"]["engine"] for c in tools if c["tool"] == "generate_image"]
        self.assertEqual(made, ["krea2", "z-image", "seedream"], "each failed take moves auto one engine up")
        inspected = [c["result"] for c in tools if c["tool"] == "inspect_image"]
        # the vision chain is qwen3.6 (not served here), then grok-4.3, then grok-4.6
        self.assertEqual(inspected[0]["model"], "xai/grok-4.3", "the vision role is asked first")
        self.assertFalse(inspected[0].get("skipped_models"), "the chat's model is not paid for when vision answers")
        self.assertIn("turbo", inspected[0]["next_engine"])
        self.assertIn("seedream", tools[4]["result"]["engine_note"])
        self.assertEqual(reviewers, ["xai/grok-4.3"] * 3)
        self.assertEqual(inspected[0]["best"], tools[0]["result"]["assets"][0]["id"], "made-up ids mapped back by position")

        # a new message starts over at the free local engine
        def once(action):
            """Run action on the first turn, then finish."""
            pending = [action]

            def reply(_body):
                actions = [pending.pop()] if pending else []
                return json.dumps({"say": "ok", "actions": actions, "done": not actions})
            return reply

        self.atlas.reply = once({"tool": "generate_image", "args": {"prompt": "Lamp"}})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Ek lamp bhi"})
        view = await self.settle(chat)
        last = [m["content"] for m in view["messages"] if m["role"] == "tool"][-1]
        self.assertEqual(last["result"]["engine"], "krea2")

        self.atlas.fail_vision.add("xai/grok-4.6")
        self.atlas.fail_vision.add("xai/grok-4.3")
        self.atlas.reply = once({"tool": "inspect_image", "args": {"asset_ids": [last["result"]["assets"][0]["id"]]}})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Check it"})
        view = await self.settle(chat)
        failed = [m["content"] for m in view["messages"] if m["role"] == "tool"][-1]
        self.assertFalse(failed["ok"])
        self.assertIn("seedream", failed["error"])

    async def test_a_failed_take_asks_before_it_spends(self):
        files = self.fake.model_files
        files["diffusion_models"].append("krea2_turbo_fp8_scaled.safetensors")
        files["text_encoders"].append("qwen3vl_4b_fp8_scaled.safetensors")
        files["vae"] = ["qwen_image_vae.safetensors"]

        def reply(body):
            first = body["messages"][0]["content"]
            if isinstance(first, list):  # the inspection call
                return json.dumps({"images": [{"asset_id": "media-attachment-0-0", "score": 3,
                                               "issues": ["bad hands"], "verdict": "retry"}],
                                   "best": "media-attachment-0-0", "advice": "Retry."})
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "", "actions": [{"tool": "generate_image",
                                                           "args": {"prompt": "Portrait", "engine": "auto"}}]})
            if turn == 1:
                ids = [a["id"] for a in tool_result(body, "generate_image")["assets"]]
                return json.dumps({"say": "", "actions": [{"tool": "inspect_image",
                                                           "args": {"asset_ids": ids, "brief": "Portrait"}}]})
            return json.dumps({"say": "That take has bad hands. Shall I spend on Seedream?", "actions": [], "done": True})

        self.atlas.reply = reply
        spent = len(self.atlas.image_requests)
        chat = await self.new_chat(model="deepseek-ai/deepseek-v4.1-flash")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Ek portrait banao"})
        view = await self.settle(chat)
        tools = [m["content"] for m in view["messages"] if m["role"] == "tool"]
        inspected = next(c["result"] for c in tools if c["tool"] == "inspect_image")
        self.assertNotIn("next_engine", inspected, "the free engines are used up, so there is nothing to step to")
        self.assertIn("needs_approval", inspected)
        self.assertIn("ask", inspected["needs_approval"].lower())
        self.assertIn("$0.01", inspected["needs_approval"], "it says what the user would be spending")
        self.assertEqual(len(self.atlas.image_requests), spent + 0, "nothing was bought without being asked")
        self.assertEqual([c["result"]["engine"] for c in tools if c["tool"] == "generate_image"], ["krea2"])

        # the user says go ahead, so the agent names the engine and that is allowed
        pending = [{"tool": "generate_image", "args": {"prompt": "Portrait", "engine": "seedream"}}]

        def approved(_body):
            actions = [pending.pop()] if pending else []
            return json.dumps({"say": "ok", "actions": actions, "done": not actions})

        self.atlas.reply = approved
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "haan, seedream use karo"})
        view = await self.settle(chat)
        last = [m["content"] for m in view["messages"] if m["role"] == "tool"][-1]
        self.assertEqual(last["result"]["engine"], "seedream", "an engine the user named is never blocked")

    async def test_render_models_are_a_setting_and_a_missing_one_is_flagged(self):
        files = self.fake.model_files
        files["diffusion_models"] = ["minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                                     "minimax_h3_ref2va_pruned_bf16.safetensors"]
        files["text_encoders"] = ["qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                                  "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]
        files["vae"] = ["minimax_h3_video_vae_fp16.safetensors", "minimax_h3_audio_vae_fp32.safetensors"]

        view = (await self.http.get("/v1/models/defaults")).json()
        self.assertIn("minimax_h3_ref2va_pruned_int8_convrot.safetensors", view["available"]["diffusion_models"])
        self.assertEqual(view["chosen"], {}, "nothing overridden yet, so the pod's own settings apply")

        saved = (await self.http.put("/v1/models/defaults", json={
            "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"})).json()
        self.assertEqual(saved["models"]["clip_name"], "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        self.assertEqual(saved["missing"], [])
        options = (await self.http.get("/v1/options")).json()
        self.assertEqual(options["default_unet"], "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                         "the setting wins over the environment, with no restart")

        bad = await self.http.put("/v1/models/defaults", json={"unet_name": "not_on_this_pod.safetensors"})
        self.assertEqual(bad.status_code, 422)
        self.assertIn("diffusion_models", bad.json()["error"], "it says which folder it looked in")

        # a file that disappears after being chosen is what silently broke renders before
        files["text_encoders"] = ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]
        health = (await self.http.get("/healthz")).json()
        self.assertFalse(health["ok"])
        self.assertEqual(health["models"], "degraded")
        self.assertIn("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", health["missing_models"])

        cleared = (await self.http.put("/v1/models/defaults", json={"clip_name": ""})).json()
        self.assertEqual(cleared["chosen"].get("clip_name"), None, '"" restores the pod\'s own choice')

    async def test_characters_own_what_they_make(self):
        cast = [{"name": "Nisha", "persona": "stylist"}, {"name": "Sonia Mausi", "persona": "aunt"},
                {"name": "Ananya", "persona": "photographer"}]
        chat = await self.new_chat(cast=cast)

        def reply(body):
            if assistant_turns(body):
                return json.dumps({"lines": [{"speaker": "Ananya", "say": "Yeh lo."}], "actions": [], "done": True})
            return json.dumps({"lines": [{"speaker": "Ananya", "say": "Main khichti hoon."}],
                               "actions": [{"tool": "generate_image", "by": "Ananya",
                                            "args": {"prompt": "a marigold garland on a door", "engine": "turbo"}}]})

        self.atlas.reply = reply
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Ek photo chahiye"})
        view = await self.settle(chat)
        tool = [m for m in view["messages"] if m["role"] == "tool"][-1]
        self.assertEqual(tool["content"]["by"]["name"], "Ananya", "the character marked on the call owns it")
        asset_id = tool["content"]["result"]["assets"][0]["id"]
        stored = self.agent.service.store.get_asset(asset_id)
        self.assertEqual(stored["by"]["name"], "Ananya")
        self.assertIn("by ananya", [t.lower() for t in stored["tags"]], "and it is findable in the library")

        inspected = [m for m in view["messages"] if m["role"] == "tool" and m["content"]["tool"] != "generate_image"]
        self.assertTrue(all("by" not in m["content"] for m in inspected),
                        "a call that makes nothing belongs to nobody")

        # a picture of several characters: one of the ones in it owns it, never somebody who isn't
        session = self.agent.get_session(chat)
        action = {"tool": "generate_image", "args": {"prompt": "Nisha and Sonia Mausi laughing on a rooftop"}}
        owners = {self.agent._owner_for(session, action)["name"] for _ in range(40)}
        self.assertEqual(owners, {"Nisha", "Sonia Mausi"}, "a group shot is owned by one of the two in it")

        # nobody named anywhere: the character who asked for it while they were talking
        asked = self.agent._owner_for(session, {"tool": "generate_image", "args": {"prompt": "a diya"}}, asked_by="Sonia Mausi")
        self.assertEqual(asked["name"], "Sonia Mausi")

        # a render belongs to a character too, and the job itself carries it
        def render_reply(body):
            made = any("TOOL RESULT render_film" in m["content"] for m in body["messages"] if m["role"] == "user")
            return json.dumps({"lines": [{"speaker": "Nisha", "say": "Bana rahi hoon."}],
                               "actions": [] if made else [{"tool": "render_film", "by": "Nisha",
                                   "args": {"script": "Nisha walks onto the terrace", "settings": {"megapixels": 0.4}}}],
                               "done": made})

        self.atlas.reply = render_reply
        film = await self.new_chat(cast=cast)
        await self.http.post(f"/v1/agent/sessions/{film}/messages", json={"text": "Ek chhota video banao"})
        view = await self.settle(film)
        render = [m for m in view["messages"] if m["role"] == "tool" and m["content"]["tool"] == "render_film"][-1]
        self.assertTrue(render["content"]["ok"], render["content"].get("error"))
        self.assertEqual(render["content"]["by"]["name"], "Nisha")
        job = (await self.http.get(f"/v1/jobs/{render['content']['result']['id']}")).json()
        self.assertEqual(job["by"]["name"], "Nisha", "the job carries its owner, not just the chat message")

    async def test_a_group_reply_without_lines_still_names_its_speakers(self):
        """Kimi K2.5 answered a three-character chat with plain "say", so every bubble showed as the lead."""
        cast = [{"name": "Nisha", "persona": "sharp-tongued stylist"}, {"name": "Sonia Mausi", "persona": "warm aunt"},
                {"name": "Ananya", "persona": "shy photographer"}]
        chat = await self.new_chat(cast=cast)

        self.atlas.reply = lambda body: json.dumps({
            "say": "Nisha: emerald lehenga lo.\nSonia Mausi: beta, pehle khana khao.\nAnanya: ...light achhi hai.",
            "actions": [], "done": True})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Kya pehnu?"})
        view = await self.settle(chat)
        reply = [m for m in view["messages"] if m["role"] == "assistant"][-1]["content"]
        self.assertEqual([line["speaker"] for line in reply["lines"]], ["Nisha", "Sonia Mausi", "Ananya"])
        self.assertNotIn("narrator", reply)

        # the group format is restated last, after the editable prompt's own REPLY FORMAT
        system = self.atlas.requests[-1]["messages"][0]["content"]
        self.assertIn("REPLY FORMAT IN THIS GROUP CHAT", system)
        self.assertGreater(system.index("REPLY FORMAT IN THIS GROUP CHAT"), system.index("REPLY FORMAT"))

        # nobody named: kept as narration rather than put in the lead's mouth
        self.atlas.reply = lambda body: json.dumps({"say": "Inspection done, scores below.", "actions": [], "done": True})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Aur?"})
        view = await self.settle(chat)
        reply = [m for m in view["messages"] if m["role"] == "assistant"][-1]["content"]
        self.assertNotIn("lines", reply)
        self.assertTrue(reply["narrator"])

    async def test_video_and_image_loras_stay_apart(self):
        """One models/loras folder holds both families: a render must not reach for a Krea 2 LoRA, and the image
        catalogue must not offer MiniMax H3 ones."""
        files = self.fake.model_files
        files["loras"] += ["krea2_mystic_xxx_v3.safetensors", "snofs_krea2.safetensors", "krea2_realism_v2.safetensors",
                           "MysticXXX_MMH3-V4-ref2va.safetensors", "H3_Motion_BoosterV2.safetensors",
                           "Krea2/krea2_identity_edit_v1_2.safetensors"]

        listed = (await self.http.get("/v1/options")).json()["available_loras"]
        self.assertIn("MysticXXX_MMH3-V4-ref2va.safetensors", listed, "video LoRAs are offered to renders")
        self.assertNotIn("krea2_mystic_xxx_v3.safetensors", listed, "image LoRAs are not")
        self.assertNotIn("snofs_krea2.safetensors", listed)
        self.assertNotIn("Krea2/krea2_identity_edit_v1_2.safetensors", listed,
                         "the identity-edit LoRA belongs to image edits, not to renders")

        image_loras = [item["file"] for item in (await self.http.get("/v1/images/options")).json()["local"]["loras"]]
        self.assertIn("krea2_mystic_xxx_v3.safetensors", image_loras)
        self.assertNotIn("MysticXXX_MMH3-V4-ref2va.safetensors", image_loras, "video LoRAs stay out of images")
        self.assertNotIn("H3_Motion_BoosterV2.safetensors", image_loras)

        # "mystic" is ambiguous across the folder, but each family sees only its own file
        render = await self.http.post("/v1/videos", json={"script": "A walk in the rain",
                                                          "settings": {"loras": [{"name": "mystic"}]}})
        self.assertEqual(render.status_code, 202, render.text)
        applied = [lora["file"] for lora in render.json()["loras"]]
        self.assertIn("MysticXXX_MMH3-V4-ref2va.safetensors", applied)

        refused = await self.http.post("/v1/videos", json={"script": "A walk in the rain",
                                                           "settings": {"loras": [{"name": "snofs_krea2.safetensors"}]}})
        self.assertEqual(refused.status_code, 422, refused.text)
        self.assertIn("image LoRA", refused.json()["error"], refused.text)

    async def test_local_krea_images_and_fallbacks(self):
        files = self.fake.model_files
        auto = (await self.http.post("/v1/images", json={"prompt": "A lamp"})).json()
        self.assertEqual(auto["engine"], "z-image")
        self.assertIn("not installed", auto["tried"][0]["skipped"])

        files["diffusion_models"].append("krea2_turbo_fp8_scaled.safetensors")
        files["text_encoders"].append("qwen3vl_4b_fp8_scaled.safetensors")
        files["vae"] = ["qwen_image_vae.safetensors"]
        files["loras"] += ["krea2_realism_v1.safetensors", "krea2_mystic_xxx_v3.safetensors", "snofs_krea2.safetensors",
                           "krea2_darkbrush.safetensors", "styles/krea2_my_custom.safetensors"]
        options = (await self.http.get("/v1/images/options")).json()
        self.assertEqual((options["local"]["installed"], options["local"]["busy"]), (True, False))
        loras = {l["file"]: l for l in options["local"]["loras"]}
        self.assertTrue(loras["krea2_realism_v1.safetensors"]["installed"])
        self.assertFalse(loras["krea2_enhancer.safetensors"]["installed"])
        self.assertEqual(loras["styles/krea2_my_custom.safetensors"]["kind"], "other")

        made = await self.http.post("/v1/images", json={"prompt": "Portrait of Maya", "n": 2, "size": "1024x1536",
                                                        "loras": [{"name": "realism"}, {"name": "darkbrush", "strength": 0.9}]})
        self.assertEqual(made.status_code, 201, made.text)
        made = made.json()
        self.assertEqual((made["engine"], len(made["assets"])), ("krea2", 2))
        self.assertIn("krea2", made["assets"][0]["tags"])
        graph = list(self.fake.prompts.values())[-1]
        nodes = {n["class_type"]: n["inputs"] for n in graph.values() if n["class_type"] != "LoraLoaderModelOnly"}
        chain = [n["inputs"] for n in graph.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(nodes["UNETLoader"]["unet_name"], "krea2_turbo_fp8_scaled.safetensors")
        self.assertEqual(nodes["CLIPLoader"]["type"], "krea2")
        self.assertEqual(nodes["CLIPLoader"]["clip_name"], "qwen3vl_4b_fp8_scaled.safetensors")
        files["text_encoders"].remove("qwen3vl_4b_fp8_scaled.safetensors")  # swapped for the bf16 encoder
        files["text_encoders"] += ["qwen3vl_8b_nvfp4.safetensors", "qwen3vl_4b_bf16.safetensors"]
        options = (await self.http.get("/v1/images/options")).json()
        self.assertEqual((options["local"]["installed"], options["local"]["files"]["clip"]), (True, "qwen3vl_4b_bf16.safetensors"))
        await self.http.post("/v1/images", json={"prompt": "A lamp", "engine": "local"})
        graph = list(self.fake.prompts.values())[-1]
        self.assertEqual(next(n["inputs"]["clip_name"] for n in graph.values() if n["class_type"] == "CLIPLoader"), "qwen3vl_4b_bf16.safetensors")
        files["text_encoders"].append("qwen3vl_4b_fp8_scaled.safetensors")
        self.assertEqual([(c["lora_name"], c["strength_model"]) for c in chain],
                         [("krea2_realism_v1.safetensors", 0.8), ("krea2_darkbrush.safetensors", 0.9),
                          ("snofs_krea2.safetensors", 0.8), ("krea2_mystic_xxx_v3.safetensors", 0.5)],
                         "the picked LoRAs, then the go-to adult pair that every local generation gets")
        self.assertEqual((nodes["KSampler"]["steps"], nodes["KSampler"]["cfg"], nodes["KSampler"]["scheduler"]), (8, 1.0, "simple"))
        self.assertEqual((nodes["EmptyLatentImage"]["width"], nodes["EmptyLatentImage"]["height"], nodes["EmptyLatentImage"]["batch_size"]), (1024, 1536, 2))
        self.assertTrue(nodes["CLIPTextEncode"]["text"].endswith(", muted minimalist sketch style"), "trigger word added")

        await self.http.post("/v1/images", json={"prompt": "Portrait", "engine": "local", "loras": [{"name": "mystic"}]})
        sampler = next(n["inputs"] for n in list(self.fake.prompts.values())[-1].values() if n["class_type"] == "KSampler")
        self.assertEqual((sampler["steps"], sampler["scheduler"]), (12, "beta"), "the LoRA's recommended sampler settings")
        pair = await self.http.post("/v1/images", json={"prompt": "x", "engine": "local", "loras": [{"name": "mystic"}, {"name": "snofs_krea2"}]})
        self.assertEqual(pair.status_code, 201, "the go-to pair works by default (agent and MCP too)")
        self.assertNotIn("note", pair.json())
        sampler = next(n["inputs"] for n in list(self.fake.prompts.values())[-1].values() if n["class_type"] == "KSampler")
        self.assertEqual((sampler["steps"], sampler["scheduler"]), (12, "beta"), "Mystic's settings apply to the pair")
        strict = await self.http.post("/v1/images", json={"prompt": "x", "loras": [{"name": "mystic"}, {"name": "snofs_krea2"}], "max_adult_loras": 1})
        self.assertEqual(strict.status_code, 422, "a LoRA error is not hidden by falling back to another engine")
        files["loras"].append("krea2_nsfw_master_turbo.safetensors")
        three = await self.http.post("/v1/images", json={"prompt": "x", "engine": "local", "loras": [
            {"name": "mystic", "strength": 0.7}, {"name": "snofs_krea2", "strength": 0.8}, {"name": "nsfw_master", "strength": 0.8}]})
        self.assertEqual(three.status_code, 201, three.text)
        self.assertIn("combined strength of 2.30", three.json()["note"])
        self.assertEqual((await self.http.post("/v1/images", json={"prompt": "x", "max_adult_loras": 4})).status_code, 422)
        spent = len(self.atlas.image_requests)
        refused = await self.http.post("/v1/images", json={"prompt": "a 16 year old girl on a beach"})
        self.assertEqual(refused.status_code, 422, "refused outright, not passed to another engine")
        self.assertIn("under 18", refused.json()["error"])
        # two rungs were still below it; a refusal must not walk down to one of them, least of all a paid one
        self.assertEqual(len(self.atlas.image_requests), spent, "a refused prompt never reaches a paid engine")

        # a LoRA for another local engine must not be reachable from a Krea 2 image, by any name
        self.fake.model_files["loras"] += ["lenovo_qwen21.safetensors", "zit_mystic_xxx.safetensors"]
        for name in ("lenovo_qwen21", "zit_mystic_xxx"):
            wrong = await self.http.post("/v1/images", json={"prompt": "A lamp", "loras": [{"name": name}]})
            self.assertEqual(wrong.status_code, 422, f"{name} is not a Krea 2 LoRA")
        images = (await self.http.get("/v1/images/options")).json()["local"]["loras"]
        self.assertNotIn("lenovo_qwen21.safetensors", [l["file"] for l in images], "another engine's LoRA isn't offered")

        # with its weights present, the local Z-Image builds its own graph rather than Krea 2's
        files = self.fake.model_files
        files["diffusion_models"].append("z_image_turbo_nvfp4.safetensors")
        files["text_encoders"].append("qwen_3_4b_fp4_mixed.safetensors")
        files["vae"].append("z_image_ae.safetensors")
        zimage = await self.http.post("/v1/images", json={"prompt": "A lamp", "engine": "z-image"})
        self.assertEqual(zimage.status_code, 201, zimage.text)
        self.assertEqual(zimage.json()["model"], "zimage/turbo", "never 'z-image/...', which means the Atlas engine")
        graph = list(self.fake.prompts.values())[-1]
        kinds = {node["class_type"] for node in graph.values()}
        self.assertIn("ModelSamplingAuraFlow", kinds, "Z-Image samples through AuraFlow")
        clip = next(n for n in graph.values() if n["class_type"] == "CLIPLoader")
        self.assertEqual(clip["inputs"]["type"], "lumina2", "not a Qwen type, whatever the file name suggests")
        sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")
        self.assertEqual(sampler["inputs"]["sampler_name"], "res_multistep")

        # Naming a LoRA names the engine. Krea 2 leads this ladder and does not have zit_mystic_xxx, and
        # an engine handed a LoRA it lacks refuses the whole request rather than stepping aside -- so with
        # engine "auto" the walk has to skip past it to the engine that actually holds the file. Before
        # Z-Image's weights arrived, a few lines above, the same call was a 422, which is still right:
        # narrowing onto an engine that is not installed would only move the failure.
        routed = await self.http.post("/v1/images", json={"prompt": "A lamp", "loras": [{"name": "zit_mystic_xxx"}]})
        self.assertEqual(routed.status_code, 201, routed.text)
        self.assertEqual(routed.json()["engine"], "zimage", "the LoRA picked the engine that has it")
        self.assertIn("Krea 2", routed.json()["note"], "and it says which engine it walked past, and why")

        for name in ("diffusion_models", "text_encoders", "vae"):
            files[name].pop()
        moved = await self.http.post("/v1/images", json={"prompt": "A lamp", "engine": "z-image"})
        self.assertEqual(moved.status_code, 422, "engine z-image now means the local engine, which isn't wired up")
        self.assertIn("local", moved.json()["error"].lower())

        self.fake.running["render"] = asyncio.get_event_loop().create_future()  # a video render holds ComfyUI
        busy = (await self.http.post("/v1/images", json={"prompt": "A lamp"})).json()
        self.assertEqual(busy["engine"], "z-image")
        # qwen21 and zimage are not installed in this fixture, so the busy Krea 2 is further down "tried"
        self.assertTrue(any("busy" in t["skipped"] for t in busy["tried"]), busy["tried"])
        self.assertEqual((await self.http.post("/v1/images", json={"prompt": "A lamp", "engine": "local"})).status_code, 422)

        # waiting: with a budget it holds for the render instead of paying, and still falls through on timeout
        await self.http.put("/v1/images/engines", json={"busy_mode": "wait", "busy_max_wait_seconds": 1})
        started = time.monotonic()
        waited = (await self.http.post("/v1/images", json={"prompt": "A lamp"})).json()
        self.assertGreaterEqual(time.monotonic() - started, 1.0, "it actually waited for the GPU")
        self.assertEqual(waited["engine"], "z-image", "still falls through rather than hanging forever")
        await self.http.put("/v1/images/engines", json={"busy_mode": "fall_through"})
        self.fake.running.pop("render")

        # once the GPU is free the wait costs nothing and the local engine runs
        await self.http.put("/v1/images/engines", json={"busy_mode": "wait", "busy_max_wait_seconds": 60})
        quick = (await self.http.post("/v1/images", json={"prompt": "A lamp"})).json()
        self.assertEqual(quick["engine"], "krea2")
        await self.http.put("/v1/images/engines", json={"busy_mode": "fall_through"})

        # Krea 2 Identity Edit: needs the comfyui-krea2edit nodes and the LoRA; auto falls back to Seedream edit
        character = made["assets"][0]["id"]
        edit = (await self.http.post("/v1/images", json={"prompt": "Same, red dress", "reference_asset_ids": [character]})).json()
        self.assertEqual(edit["model"], "bytedance/seedream-v5.0-pro/edit")
        self.assertTrue(any("krea2_identity_edit" in t["skipped"] for t in edit["tried"]), edit["tried"])
        self.assertEqual((await self.http.post("/v1/images", json={"prompt": "x", "engine": "local", "reference_asset_ids": [character]})).status_code, 422)
        files["loras"] += ["Krea2/krea2_identity_edit_v1_2_r128.safetensors", "Krea2/krea2_identity_edit_v1_2.safetensors"]
        self.fake.missing_nodes = {"Krea2EditGroundedEncode"}
        options = (await self.http.get("/v1/images/options")).json()["local"]
        self.assertEqual(options["edit"]["missing"], ["custom node Krea2EditGroundedEncode (comfyui-krea2edit)"])
        self.assertNotIn("krea2_identity_edit", json.dumps(options["loras"]), "the edit LoRA isn't offered for text-to-image")
        self.fake.missing_nodes = set()
        options = (await self.http.get("/v1/images/options")).json()["local"]
        self.assertEqual((options["edit"]["installed"], options["edit"]["lora"]), (True, "Krea2/krea2_identity_edit_v1_2.safetensors"))

        edit = await self.http.post("/v1/images", json={"prompt": "Change her outfit to a red raincoat", "reference_asset_ids": [character],
                                                        "loras": [{"name": "realism_v1"}]})
        self.assertEqual(edit.status_code, 201, edit.text)
        edit = edit.json()
        self.assertEqual((edit["engine"], edit["model"]), ("krea2-edit", "krea2/identity-edit"))
        self.assertEqual([l["file"] for l in edit["loras"]],
                         ["Krea2/krea2_identity_edit_v1_2.safetensors", "krea2_realism_v1.safetensors",
                          "snofs_krea2.safetensors", "krea2_mystic_xxx_v3.safetensors"],
                         "editing a picture made here is a fictional character, so it gets the adult pair too")
        graph = list(self.fake.prompts.values())[-1]
        by = {n["class_type"]: n["inputs"] for n in graph.values()}
        chain = [n["inputs"] for n in graph.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual((chain[0]["lora_name"], chain[0]["strength_model"]), ("Krea2/krea2_identity_edit_v1_2.safetensors", 1.0))
        self.assertEqual(by["LoadImage"]["image"], made["assets"][0]["path"])
        self.assertEqual((by["Krea2EditModelPatch"]["ref_boost"], by["Krea2EditModelPatch"]["fit_mode"]), (4.0, "fit"))
        self.assertEqual(by["Krea2EditModelPatch"]["model"], [f"l{len(chain) - 1}", 0])
        self.assertNotIn("source_latent_b", by["Krea2EditModelPatch"])
        encodes = [n["inputs"] for n in graph.values() if n["class_type"] == "Krea2EditGroundedEncode"]
        self.assertEqual(sorted(e["prompt"] for e in encodes), ["", "Change her outfit to a red raincoat"])
        self.assertEqual((by["KSampler"]["steps"], by["KSampler"]["cfg"], by["KSampler"]["model"]), (10, 1.0, ["patch", 0]))
        self.assertEqual((by["EmptySD3LatentImage"]["width"], by["EmptySD3LatentImage"]["height"]), (992, 992), "about 1 MP")

        person = (await self.http.post("/v1/images", json={"prompt": "A woman", "engine": "local"})).json()["assets"][0]["id"]
        both = (await self.http.post("/v1/images", json={"prompt": "Place this person at the cafe table", "ref_boost": 6,
                                                         "reference_asset_ids": [character, person], "n": 2})).json()
        self.assertEqual(both["engine"], "krea2-edit")
        graphs = list(self.fake.prompts.values())[-2:]
        patch = next(n["inputs"] for n in graphs[-1].values() if n["class_type"] == "Krea2EditModelPatch")
        self.assertEqual((patch["ref_boost"], patch["source_latent_b"]), (6.0, ["enc2", 0]))
        seeds = [next(n["inputs"]["seed"] for n in g.values() if n["class_type"] == "KSampler") for g in graphs]
        self.assertEqual(seeds[1], seeds[0] + 1, "n edits run as separate prompts")
        # Blackwell cuDNN has no plan for the likeness boost's attention mask: retry the edit at 1.0
        def cudnn(prompt):
            patch = next((n["inputs"] for n in prompt.values() if n["class_type"] == "Krea2EditModelPatch"), None)
            return "cuDNN Frontend error: No valid execution plans built." if patch and patch["ref_boost"] != 1.0 else None
        self.fake.fail_image = cudnn
        retried = (await self.http.post("/v1/images", json={"prompt": "Red raincoat", "reference_asset_ids": [character]})).json()
        self.assertEqual(retried["engine"], "krea2-edit")
        self.assertIn("likeness boost (4) fails", retried["note"])
        boosts = [next(n["inputs"]["ref_boost"] for n in p.values() if n["class_type"] == "Krea2EditModelPatch")
                  for p in list(self.fake.prompts.values())[-2:]]
        self.assertEqual(boosts, [4.0, 1.0])
        self.assertFalse((await self.http.get("/v1/images/options")).json()["local"]["edit"]["boost"])
        again = (await self.http.post("/v1/images", json={"prompt": "Blue raincoat", "n": 2, "reference_asset_ids": [character]})).json()
        boosts = [next(n["inputs"]["ref_boost"] for n in p.values() if n["class_type"] == "Krea2EditModelPatch")
                  for p in list(self.fake.prompts.values())[-2:]]
        self.assertEqual((boosts, len(again["assets"])), ([1.0, 1.0], 2), "after a failure, edits go straight to 1.0")
        self.fake.fail_image = lambda prompt: "CUDA out of memory"
        oom = await self.http.post("/v1/images", json={"prompt": "Red raincoat", "engine": "local", "reference_asset_ids": [character]})
        self.assertEqual(oom.status_code, 422)
        self.assertIn("in KSampler (node 7): CUDA out of memory", oom.text)
        self.fake.fail_image = None
        logs = (await self.http.get("/v1/debug/comfy-logs", params={"grep": "cudnn"})).json()
        self.assertEqual(logs["lines"], ["[Hawk H3] masked attention skips cuDNN on this Blackwell GPU"])
        three = (await self.http.post("/v1/images", json={"prompt": "Group shot", "reference_asset_ids": [character, person, character]})).json()
        self.assertEqual(three["model"], "bytedance/seedream-v5.0-pro/edit")

        # uploaded photos may show real people: no sexual edits, no adult LoRAs; generated characters follow the normal rules
        photo = (await self.http.post("/v1/assets", files={"files": ("me.png", tiny_png(color=(10, 20, 30)), "image/png")})).json()["assets"][0]["id"]
        for body in ({"prompt": "Make her naked"}, {"prompt": "Beach photo", "loras": [{"name": "mystic"}]}):
            refused = await self.http.post("/v1/images", json={**body, "reference_asset_ids": [photo]})
            self.assertEqual(refused.status_code, 422, body)
            self.assertIn("Refused", refused.text)
        fine = await self.http.post("/v1/images", json={"prompt": "Change the background to a beach", "reference_asset_ids": [photo]})
        self.assertEqual(fine.json()["engine"], "krea2-edit")
        self.assertEqual([l["file"] for l in fine.json()["loras"]], ["Krea2/krea2_identity_edit_v1_2.safetensors"],
                         "a photo edit never gets the adult pair: it may be a real person")
        derived = fine.json()["assets"][0]["id"]  # made from the photo: still counts as the photo, edit after edit
        again = (await self.http.post("/v1/images", json={"prompt": "Same, sunset", "reference_asset_ids": [derived]})).json()["assets"][0]["id"]
        for ref in (derived, again):
            laundered = await self.http.post("/v1/images", json={"prompt": "Same woman, evening", "reference_asset_ids": [ref],
                                                                 "loras": [{"name": "mystic"}]})
            self.assertEqual(laundered.status_code, 422, "an edit of an upload can't be re-edited with adult LoRAs")
        adult = await self.http.post("/v1/images", json={"prompt": "Same woman, evening", "reference_asset_ids": [character], "loras": [{"name": "mystic"}]})
        self.assertEqual(adult.status_code, 201, "generated (fictional) characters can use adult LoRAs")
        turbo = (await self.http.post("/v1/images", json={"prompt": "x", "engine": "turbo", "reference_asset_ids": [character]})).json()
        self.assertEqual(turbo["model"], "bytedance/seedream-v5.0-pro/edit")

    async def test_generate_and_edit_images(self):
        agent_module.WAIT_POLL_SECONDS = 0.05
        created = (await self.http.post("/v1/images", json={"prompt": "A fit model in her forties, studio portrait", "n": 2, "size": "1536x2048"})).json()
        self.assertEqual(created["model"], "z-image/turbo", "cheap text-to-image by default")
        self.assertEqual(len(created["assets"]), 2)
        first = created["assets"][0]
        self.assertEqual((first["kind"], first["filename"][:4]), ("image", "gen_"))
        self.assertEqual(self.atlas.image_requests[-2:], [  # z-image makes one image per request
            {"model": "z-image/turbo", "prompt": "A fit model in her forties, studio portrait", "size": "1536*2048", "prompt_extend": False, "seed": -1}] * 2)
        async with httpx.AsyncClient() as browser:  # signed links need no token
            thumb = await browser.get(first["thumb_url"])
            full = await browser.get(first["file_url"])
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(full.content[:4], b"\x89PNG")
        try:
            import PIL  # noqa: F401
            self.assertEqual((thumb.headers["content-type"], thumb.content[:3]), ("image/jpeg", b"\xff\xd8\xff"))
        except ImportError:
            pass
        listed = (await self.http.get("/v1/assets")).json()["assets"]
        self.assertTrue(all("file_url" in a for a in listed) and "thumb_url" in listed[0])

        def reply(body):
            if assistant_turns(body) == 0:
                return json.dumps({"say": "Making her outfit variation.", "actions": [{"tool": "generate_image", "args": {
                    "prompt": "Same woman, red satin dress, white studio", "reference_asset_ids": [first["asset_id"] if "asset_id" in first else first["id"]]}}]})
            result = tool_result(body, "generate_image")
            return json.dumps({"say": f"Here it is: {result['assets'][0]['thumb_url']}", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Put her in a red dress", "attachments": [first["id"]]})
        view = await self.settle(chat)
        tool = next(m for m in view["messages"] if m["role"] == "tool")["content"]
        self.assertTrue(tool["ok"], tool)
        self.assertEqual(tool["result"]["model"], "bytedance/seedream-v5.0-pro/edit")
        edit_payload = self.atlas.image_requests[-1]
        self.assertTrue(edit_payload["images"][0].startswith("data:image/png;base64,"))
        self.assertIn("thumb_url", view["messages"][0]["content"]["attachments"][0])
        self.assertIn("&w=320", view["messages"][-1]["content"]["say"])

        audio = (await self.http.post("/v1/assets", files={"files": ("beat.mp3", b"ID3" + b"0" * 64, "audio/mpeg")})).json()["assets"][0]
        bad = await self.http.post("/v1/images", json={"prompt": "x", "reference_asset_ids": [audio["id"]]})
        self.assertEqual(bad.status_code, 422)
        wrong = await self.http.post("/v1/images", json={"prompt": "x", "model": "bytedance/seedream-v5.0-pro/edit"})
        self.assertEqual(wrong.status_code, 422)

    async def test_prompts_are_editable(self):
        prompts = {p["name"]: p for p in (await self.http.get("/v1/prompts")).json()["prompts"]}
        self.assertTrue(prompts["agent"]["is_default"] and prompts["planner"]["is_default"])
        self.assertIn("{{TOOLS}}", prompts["agent"]["text"])
        self.assertIn('"segments"', prompts["planner"]["text"])
        self.assertIn("under 18", prompts["agent"]["platform_rules"])
        self.assertNotIn("under 18", prompts["agent"]["text"], "platform rules are not part of the editable text")

        custom = ("You are Test Director.\nPERSONA: {{PERSONA}}\nCRITERIA: always use 9:16 and one location.\n{{TOOLS}}\n"
                  'Reply with JSON {"say": "", "actions": [], "done": true}.')
        saved = (await self.http.put("/v1/prompts/agent", json={"text": custom})).json()
        self.assertEqual((saved["is_default"], saved["warnings"]), (False, []))
        self.atlas.reply = lambda body: json.dumps({"say": "ok", "actions": [], "done": True})
        chat = await self.new_chat(persona="Moody noir cinematographer")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "hi"})
        await self.settle(chat)
        system = self.atlas.requests[-1]["messages"][0]["content"]
        self.assertTrue(system.startswith("You are Test Director."))
        self.assertIn("PERSONA: Moody noir cinematographer", system)
        self.assertIn("always use 9:16", system)
        self.assertIn("- render_film:", system)
        self.assertNotIn("HOW YOU WORK", system)
        # Tied to the constant rather than to its closing words: the rules gained a paragraph explaining
        # that the two bans are the whole list, and a literal ending silently went stale instead of
        # reporting that the block had changed. What matters is that the whole block is still appended.
        from hawk_api.prompts import PLATFORM_RULES

        self.assertTrue(
            system.rstrip().endswith(PLATFORM_RULES.rstrip()),
            "a custom agent prompt must still carry the platform rules, whole and last",
        )

        without_tools = (await self.http.put("/v1/prompts/agent", json={"text": "Minimal. {{PERSONA}}"})).json()
        self.assertTrue(any("{{TOOLS}}" in w for w in without_tools["warnings"]))
        self.assertEqual(without_tools["history"][0]["text"], custom)
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "again"})
        await self.settle(chat)
        self.assertIn("\n\nTOOLS\n- ", self.atlas.requests[-1]["messages"][0]["content"])

        reset = (await self.http.post("/v1/prompts/agent/reset")).json()
        self.assertTrue(reset["is_default"])
        self.assertEqual(len(reset["history"]), 2)

        # The planner runs in the gateway now, so its prompt reaches the provider in a system message rather
        # than a node widget. Nothing about a graph is asserted here because a plan no longer builds one.
        planner_text = 'Custom planner guide. Return JSON {"segments": [...]}.'
        self.assertEqual((await self.http.put("/v1/prompts/planner", json={"text": planner_text})).json()["warnings"], [])
        system = await self.planner_system_message({"story": "A walk"})
        self.assertTrue(system.startswith(planner_text), system[:200])
        self.assertIn("PLATFORM RULES", system, "an edited planner prompt still gets the platform rules appended")
        await self.http.post("/v1/prompts/planner/reset")
        system = await self.planner_system_message({"story": "A walk"})
        self.assertNotIn(planner_text, system, "a reset prompt must not keep sending the edited text")
        self.assertTrue(system.strip(), "after a reset the planner sends hawk_h3's own instructions, not nothing")
        self.assertEqual((await self.http.get("/v1/prompts/nope")).status_code, 404)

    async def test_invalid_json_is_repaired_then_fails(self):
        replies = iter(["Sure! I will do it.", json.dumps({"say": "Fixed.", "actions": [], "done": True})])
        self.atlas.reply = lambda body: next(replies)
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "hi"})
        view = await self.settle(chat)
        self.assertEqual(view["session"]["status"], "idle")
        self.assertTrue(any(m["role"] == "note" and m["content"].get("kind") == "repair" for m in view["messages"]))
        self.assertEqual(view["messages"][-1]["content"]["say"], "Fixed.")

        self.atlas.reply = lambda body: "still not json"
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "again"})
        view = await self.settle(chat)
        self.assertEqual(view["session"]["status"], "error")

    async def test_stop_and_conflict(self):
        self.atlas.delay = 0.3
        self.atlas.reply = lambda body: json.dumps({"say": "Looking.", "actions": [{"tool": "list_references", "args": {}}]})
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "loop"})
        busy = await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "another"})
        self.assertEqual(busy.status_code, 409)
        await asyncio.sleep(0.5)
        stopped = (await self.http.post(f"/v1/agent/sessions/{chat}/stop")).json()
        self.assertEqual(stopped["status"], "stopping")
        view = await self.settle(chat)
        self.assertEqual(view["session"]["status"], "idle")
        self.assertEqual(view["messages"][-1]["content"]["text"], "Stopped by you.")
        self.assertEqual((await self.http.delete(f"/v1/agent/sessions/{chat}")).status_code, 200)
        self.assertEqual((await self.http.get(f"/v1/agent/sessions/{chat}")).status_code, 404)

    async def test_old_messages_are_summarised(self):
        self.agent.compact_tokens, self.agent.keep_messages = 1, 2

        def reply(body):
            if is_summary(body):
                return "SUMMARY: user wants a chai ad"
            return json.dumps({"say": "ok", "actions": [] if assistant_turns(body) else [{"tool": "list_references", "args": {}}], "done": False})

        self.atlas.reply = reply
        chat = await self.new_chat()
        for text in ("first", "second"):
            await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": text})
            view = await self.settle(chat)
        self.assertEqual(view["session"]["summary"], "SUMMARY: user wants a chai ad")
        self.assertGreater(view["session"]["summary_upto"], 0)
        summaries = [r for r in self.atlas.requests if is_summary(r)]
        self.assertEqual(summaries[0]["model"], "deepseek-ai/deepseek-v4.1-flash", "summaries use the cheap model")
        last = [r for r in self.atlas.requests if not is_summary(r)][-1]
        self.assertTrue(any("SUMMARY OF THE EARLIER CONVERSATION" in m["content"] for m in last["messages"] if m["role"] == "system"))

    async def test_compaction_saves_tokens(self):
        long_prompt = "A very detailed portrait prompt. " * 60

        def reply(body):
            if is_summary(body):
                return "SUMMARY: made a portrait of Maya (asset ids in the tool results)."
            turn = assistant_turns(body)
            if turn == 0:
                return json.dumps({"say": "Making it.", "actions": [{"tool": "generate_image", "args": {"prompt": long_prompt}}]})
            return json.dumps({"say": "Done.", "actions": [], "done": True})

        self.atlas.reply = reply
        self.atlas.usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 800}}
        chat = await self.new_chat(model="xai/grok-4.6")
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Photo banao"})
        view = await self.settle(chat)
        asset_id = [m for m in view["messages"] if m["role"] == "tool"][0]["content"]["result"]["assets"][0]["id"]
        usage = [m["content"]["usage"] for m in view["messages"] if m["role"] == "assistant"]
        self.assertEqual((usage[0]["in"], usage[0]["out"], usage[0]["cached"], usage[0]["model"]), (1000, 100, 800, "xai/grok-4.6"))
        self.assertAlmostEqual(usage[0]["cost_usd"], 200 * 2e-6 + 800 * 5e-7 + 100 * 6e-6, places=7, msg="cached input at the cache price")

        # the current turn is sent in full; the tool list shows render_film's schema only after describe_tool
        current = self.atlas.requests[-1]["messages"]
        self.assertIn("sha256", current[-1]["content"])
        system = current[0]["content"]
        self.assertIn('call describe_tool {"name": "render_film"}', system)
        self.assertIn("generate_image", system)

        self.atlas.reply = lambda body: json.dumps({"say": "ok", "actions": [] if assistant_turns(body) > 2 else
                                                    [{"tool": "describe_tool", "args": {"name": "render_film"}}], "done": False})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "Ab video"})
        await self.settle(chat)
        later = self.atlas.requests[-1]["messages"]
        history = "\n".join(m["content"] for m in later[1:])
        self.assertIn(asset_id, history, "ids survive the trim")
        self.assertNotIn("sha256", history, "an earlier turn's raw tool details are trimmed")
        self.assertNotIn(long_prompt, history, "an earlier turn's long arguments are cut")
        self.assertNotIn('call describe_tool {"name": "render_film"}', later[0]["content"], "schema shown once described")

        # Enough conversation that a compaction has something to fold: it fires at ~20k tokens in real use, and
        # the tool catalogue no longer shrinks when it does (that shrinking is what used to throw away the cached
        # prefix), so on a three-message chat the folding has less to win back than the resident schema costs.
        for n in range(14):
            await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": f"aur batao {n} " * 40})
            await self.settle(chat)

        before = self.agent.store.messages(chat)
        self.atlas.reply = reply
        compacted = await self.http.post(f"/v1/agent/sessions/{chat}/compact")
        self.assertEqual(compacted.status_code, 200, compacted.text)
        body = compacted.json()
        self.assertTrue(body["compacted"])
        self.assertLess(body["after"], body["before"])
        self.assertTrue(body["session"]["summary"].startswith("SUMMARY"))
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()
        self.assertEqual(len(view["messages"]), len(before) + 1, "nothing is deleted; a note is added")
        self.assertEqual(view["messages"][-1]["content"]["kind"], "compact")
        again = (await self.http.post(f"/v1/agent/sessions/{chat}/compact")).json()
        self.assertFalse(again["compacted"])

    async def test_forgetting_a_reply_keeps_it_out_of_the_prompt_until_restored(self):
        self.atlas.reply = lambda body: json.dumps({"say": "Nisha wore the emerald lehenga.", "actions": [], "done": True})
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "What did she wear?"})
        view = await self.settle(chat)
        reply = [m for m in view["messages"] if m["role"] == "assistant"][-1]

        forgotten = await self.http.delete(f"/v1/agent/sessions/{chat}/messages/{reply['id']}")
        self.assertEqual(forgotten.status_code, 200, forgotten.text)
        self.assertEqual(forgotten.json()["forgotten"], [reply["id"]])
        self.assertFalse(forgotten.json()["rebuilt"], "nothing was summarised yet")

        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()
        kept = next(m for m in view["messages"] if m["id"] == reply["id"])
        self.assertTrue(kept["excluded"], "the bubble stays in Studio, marked")

        self.atlas.reply = lambda body: json.dumps({"say": "ok", "actions": [], "done": True})
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "and after that?"})
        await self.settle(chat)
        sent = "\n".join(m["content"] for m in self.atlas.requests[-1]["messages"])
        self.assertNotIn("emerald lehenga", sent, "a forgotten reply is never sent again")
        self.assertIn("What did she wear?", sent, "the rest of the chat is untouched")

        restored = await self.http.post(f"/v1/agent/sessions/{chat}/messages/{reply['id']}/restore")
        self.assertEqual(restored.status_code, 200, restored.text)
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "once more"})
        await self.settle(chat)
        self.assertIn("emerald lehenga", "\n".join(m["content"] for m in self.atlas.requests[-1]["messages"]))

    async def test_forget_last_takes_the_tool_results_with_it_and_purge_removes_the_row(self):
        def reply(body):
            if assistant_turns(body):
                return json.dumps({"say": "Here it is.", "actions": [], "done": True})
            return json.dumps({"say": "Looking.", "actions": [{"tool": "list_references", "args": {}}]})

        self.atlas.reply = reply
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "references dikhao"})
        view = await self.settle(chat)
        with_tool = [m for m in view["messages"] if m["role"] == "assistant"][0]
        tool_row = next(m for m in view["messages"] if m["role"] == "tool")

        result = (await self.http.post(f"/v1/agent/sessions/{chat}/forget_last")).json()
        self.assertEqual(result["forgotten"], [[m for m in view["messages"] if m["role"] == "assistant"][-1]["id"]])

        forgotten = (await self.http.delete(f"/v1/agent/sessions/{chat}/messages/{with_tool['id']}")).json()
        self.assertIn(tool_row["id"], forgotten["forgotten"], "a reply takes its tool results with it")
        hidden = self.agent.store.messages(chat)
        self.assertEqual([m["id"] for m in hidden if m["role"] in ("assistant", "tool")], [],
                         "nothing the model said is left in the prompt")

        purged = await self.http.delete(f"/v1/agent/sessions/{chat}/messages/{with_tool['id']}?mode=purge")
        self.assertEqual(purged.status_code, 200, purged.text)
        view = (await self.http.get(f"/v1/agent/sessions/{chat}")).json()
        self.assertNotIn(with_tool["id"], [m["id"] for m in view["messages"]], "purged rows are gone from Studio too")
        self.assertNotIn(tool_row["id"], [m["id"] for m in view["messages"]])
        self.assertEqual((await self.http.delete(f"/v1/agent/sessions/{chat}/messages/{with_tool['id']}")).status_code, 404)

    async def test_forgetting_a_summarised_reply_rebuilds_the_summary(self):
        self.agent.compact_tokens, self.agent.keep_messages = 1, 2

        def reply(body):
            if is_summary(body):
                return "SUMMARY: talked about the emerald lehenga"
            return json.dumps({"say": "Noted.", "actions": [], "done": True})

        self.atlas.reply = reply
        chat = await self.new_chat()
        for text in ("first", "second", "third"):
            await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": text})
            view = await self.settle(chat)
        session = view["session"]
        self.assertTrue(session["summary"], "the chat has been summarised")
        old = next(m for m in view["messages"] if m["id"] <= session["summary_upto"] and m["role"] == "assistant")

        result = (await self.http.delete(f"/v1/agent/sessions/{chat}/messages/{old['id']}")).json()
        self.assertTrue(result["rebuilt"], "the summary covered it, so it is dropped")
        self.assertEqual(result["session"]["summary"], "")
        self.assertEqual(result["session"]["summary_upto"], 0)

    async def test_forgetting_waits_for_the_agent_to_finish(self):
        self.atlas.delay = 0.3
        self.atlas.reply = lambda body: json.dumps({"say": "Working.", "actions": [{"tool": "list_references", "args": {}}]})
        chat = await self.new_chat()
        await self.http.post(f"/v1/agent/sessions/{chat}/messages", json={"text": "go"})
        await asyncio.sleep(0.2)
        busy = await self.http.post(f"/v1/agent/sessions/{chat}/forget_last")
        self.assertEqual(busy.status_code, 409)
        await self.http.post(f"/v1/agent/sessions/{chat}/stop")
        await self.settle(chat)

    def test_databases_from_before_forgetting_still_open(self):
        import sqlite3

        from hawk_api.agent import AgentStore
        path = os.path.join(tempfile.mkdtemp(), "old.sqlite3")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE agent_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
                   "role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL)")
        db.execute("INSERT INTO agent_messages (session_id, role, content, created_at) VALUES ('s', 'user', '{}', 1)")
        db.commit()
        db.close()
        store = AgentStore(path)  # migrates the column in
        self.assertEqual([m["id"] for m in store.messages("s")], [1])
        store.set_excluded("s", [1], True)
        self.assertEqual(store.messages("s"), [])
        self.assertTrue(store.messages("s", include_hidden=True)[0]["excluded"])


class Pieces(unittest.IsolatedAsyncioTestCase):
    def test_image_lora_catalogue_upgrades(self):
        from hawk_api.local_images import load_catalogue
        path = os.path.join(tempfile.mkdtemp(), "image_loras.json")
        with open(path, "w") as handle:  # a pod's copy of an older catalogue
            json.dump({"loras": [{"file": "krea2_enhancer.safetensors", "kind": "detail", "notes": "old"}]}, handle)
        items = {item.file: item for item in load_catalogue(path)}
        self.assertTrue(items["krea2_enhancer.safetensors"].notes.startswith("AVOID"))
        self.assertTrue(items["snofs_krea2.safetensors"].notes.startswith("GO-TO"))
        self.assertTrue(os.path.exists(path + ".bak"))
        with open(path) as handle:
            data = json.load(handle)
        data["loras"][0]["strength"] = 0.33
        with open(path, "w") as handle:
            json.dump(data, handle)
        self.assertEqual(load_catalogue(path)[0].strength, 0.33, "edits to a current copy are kept")

    async def test_local_generation_attaches_the_adult_pair_by_default(self):
        from hawk_api.local_images import DEFAULT_ADULT_LORAS, LocalImageEngine

        PAIR = DEFAULT_ADULT_LORAS["krea2"]

        class Catalogue(LocalImageEngine):
            def __init__(self, adult_default=True, stored=None):
                self.adult_default = adult_default
                # stored=None means the user has never set defaults, so the shipped pair applies
                self.service = SimpleNamespace(available_models=self._files,
                                               image_engines=SimpleNamespace(defaults=lambda _f: stored))

            async def _files(self, _kind):
                return list(PAIR) + ["krea2_realism_v2.safetensors"]

            async def catalogue(self, family=""):
                from hawk_api.local_images import ImageLora
                return [ImageLora(file=PAIR[0], label="SNOFS", kind="adult", strength=0.8, installed=True),
                        ImageLora(file=PAIR[1], label="Mystic XXX v3", kind="adult", strength=0.5, installed=True),
                        ImageLora(file="krea2_nsfw_v4.safetensors", label="NSFW v4", kind="adult", strength=0.8, installed=True),
                        ImageLora(file="krea2_realism_v2.safetensors", label="Realism v2", kind="realism", strength=0.7, installed=True)]

        engine = Catalogue()
        chosen, _, _ = await engine.resolve_loras(None, adult_default=True)
        self.assertEqual([f for f, _ in chosen], list(PAIR), "nothing asked for: the go-to pair")
        self.assertEqual([s for _, s in chosen], [0.8, 0.5], "at their recommended strengths")

        chosen, _, _ = await engine.resolve_loras([{"name": "krea2_realism_v2.safetensors"}], adult_default=True)
        self.assertEqual([f for f, _ in chosen], ["krea2_realism_v2.safetensors", *PAIR],
                         "a realism pick keeps the pair too")

        chosen, _, _ = await engine.resolve_loras([{"name": "krea2_nsfw_v4.safetensors"}], adult_default=True)
        self.assertEqual([f for f, _ in chosen], ["krea2_nsfw_v4.safetensors"], "an explicit adult pick wins")

        chosen, _, _ = await engine.resolve_loras(None, adult_default=False)
        self.assertEqual(chosen, [], "a photo edit and a disabled default get nothing")

        # a LoRA nobody asked for must not quietly change steps, scheduler or sampler for ordinary images
        _, used, _ = await engine.resolve_loras([{"name": "krea2_realism_v2.safetensors"}], adult_default=True)
        self.assertEqual([i.automatic for i in used], [False, True, True])
        _, used, _ = await engine.resolve_loras([{"name": "snofs_krea2.safetensors"}], adult_default=True)
        self.assertEqual([i.automatic for i in used], [False], "asking for it yourself keeps its sampler hints")

        # naming one of the defaults must not apply it twice at double strength
        chosen, _, _ = await engine.resolve_loras([{"name": "snofs_krea2.safetensors", "strength": 0.9}], adult_default=True)
        self.assertEqual([f for f, _ in chosen].count("snofs_krea2.safetensors"), 1, "added once, not twice")
        self.assertEqual(dict(chosen)["snofs_krea2.safetensors"], 0.9, "at the strength that was asked for")

        # Studio's panel replaces the shipped pair for that family, and an empty list switches it off
        picked = Catalogue(stored=[{"name": "krea2_nsfw_v4.safetensors", "strength": 0.6}])
        chosen, _, _ = await picked.resolve_loras(None, adult_default=True)
        self.assertEqual(chosen, [("krea2_nsfw_v4.safetensors", 0.6)], "the stored default wins over the shipped one")
        off = Catalogue(stored=[])
        self.assertEqual(await off.resolve_loras(None, adult_default=True), ([], [], []),
                         "switched off is not the same as never set")

    def test_a_third_character_is_not_talked_over(self):
        """Two characters naming each other every line used to lock the third out of the conversation."""
        from hawk_api.cast_talk import next_speaker
        cast = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        names = ["Nisha", "Sonia Mausi", "Ananya"]
        spoke, index = [], 0
        for _ in range(12):  # Nisha and Ananya keep addressing each other by name
            said = "Ananya, dekh na" if index == 0 else "Nisha, tu bata"
            index = next_speaker(cast, names, index, said, spoke)
            spoke.append(index)
        self.assertIn(1, spoke, "Sonia Mausi gets the floor")
        gaps = [n for n, who in enumerate(spoke) if who == 1]
        self.assertLessEqual(max(b - a for a, b in zip(gaps, gaps[1:])) if len(gaps) > 1 else gaps[0], 4,
                             "and keeps getting it, at least every few turns")

    def test_naming_still_decides_a_normal_turn(self):
        from hawk_api.cast_talk import next_speaker
        cast = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        names = ["Nisha", "Sonia Mausi", "Ananya"]
        self.assertEqual(next_speaker(cast, names, 0, "Ananya, tera kya plan hai?", [1, 2, 0]), 2)

    def test_parse_reply(self):
        self.assertEqual(parse_reply('```json\n{"say": "a", "actions": [{"tool": "x"}]}\n```'),
                         {"say": "a", "actions": [{"tool": "x", "args": {}}], "done": False})
        self.assertEqual(parse_reply('Here: {"say": "b", "actions": [], "done": true} ok')["done"], True)
        self.assertIsNone(parse_reply("no json here"))
        self.assertIsNone(parse_reply('{"actions": [{"name": "x"}]}'))
        stray = parse_reply('{"lines": [{"speaker": "Sam", "say": "hi"}], "actions": [{"tool": "make_video", '
                            '"args": {"shots": ["a"]}, "by": "Sam"}, "done", false], "done": false}')
        self.assertEqual([(a["tool"], a.get("by")) for a in stray["actions"]], [("make_video", "Sam")],
                         "stray items in the list are skipped, the video kept")

    async def test_restart_marks_running_chats_idle(self):
        path = os.path.join(tempfile.mkdtemp(), "jobs.sqlite3")
        service = SimpleNamespace(settings=Settings(token=TOKEN, data_dir=os.path.dirname(path)), atlas=None)
        agents = AgentService(service, mcp=None, store=AgentStore(path))
        session = agents.create_session(persona="x")
        session["status"] = "running"
        agents.store.save_session(session)
        await AgentService(service, mcp=None, store=AgentStore(path)).start()
        view = agents.view(session["id"])
        self.assertEqual(view["session"]["status"], "idle")
        self.assertIn("server restart", view["messages"][-1]["content"]["text"])


class Attribution(unittest.TestCase):
    """Who a picture belongs to and who is in it, without a server: _attribution is pure enough to call."""

    def setUp(self):
        path = os.path.join(tempfile.mkdtemp(), "jobs.sqlite3")
        service = SimpleNamespace(settings=Settings(token=TOKEN, data_dir=os.path.dirname(path)), atlas=None)
        self.agents = AgentService(service, mcp=None, store=AgentStore(path))
        self.session = {"id": "s1", "cast": [{"id": "m1", "name": "Maya", "persona": "stylist"},
                                             {"id": "m2", "name": "Riya", "persona": "director"}]}

    def attribute(self, prompt, **kwargs):
        return self.agents._attribution(self.session, {"tool": "generate_image", "args": {"prompt": prompt}}, **kwargs)

    def test_whoever_asked_owns_it_not_whoever_is_in_it(self):
        found = self.attribute("a photo of Riya laughing", asked_by="Maya")
        self.assertEqual(found["by"]["name"], "Maya", "asking for a photo is what makes it yours")
        self.assertEqual([p["name"] for p in found["of"]], ["Riya"], "and Riya is the one in it")

    def test_a_lora_file_name_is_not_a_mention_of_anyone(self):
        action = {"tool": "generate_image",
                  "args": {"prompt": "a marigold garland", "loras": [{"file": "riya_v2.safetensors"}]}}
        found = self.agents._attribution(self.session, action)
        self.assertIsNone(found["by"], "a file name is not somebody standing in the picture")
        self.assertEqual(found["of"], [])

    def test_a_first_name_two_of_them_share_names_neither(self):
        session = {"id": "s2", "cast": [{"id": "a", "name": "Riya Sharma"}, {"id": "b", "name": "Riya Kapoor"}]}
        found = self.agents._attribution(session, {"tool": "generate_image", "args": {"prompt": "Riya on the terrace"}})
        self.assertIsNone(found["by"], "with two Riyas in the room, \"Riya\" picks out neither")
        self.assertEqual(found["of"], [])

    def test_nothing_to_go_on_means_nobody_rather_than_a_guess(self):
        found = self.attribute("a diya on a windowsill")
        self.assertIsNone(found["by"], "a made-up owner reads exactly like a real one once it is stored")

    def test_a_group_shot_is_owned_by_one_of_the_people_in_it(self):
        owners = {self.attribute("Maya and Riya on a rooftop")["by"]["name"] for _ in range(40)}
        self.assertEqual(owners, {"Maya", "Riya"}, "somebody in the picture was holding the phone")
        self.assertEqual(self.attribute("Maya and Riya on a rooftop")["by"]["how"], "group",
                         "and it is marked a draw, so it never becomes a tag to filter on")

    def test_the_user_can_own_a_picture_too(self):
        action = {"tool": "generate_image", "args": {"prompt": "a diya"}, "by": "user"}
        self.assertEqual(self.agents._attribution(self.session, action)["by"]["member"], "user")

    def test_a_candid_is_by_one_person_and_of_another(self):
        cast, names = self.session["cast"], ["Maya", "Riya"]
        turn = {"make": "candid of Riya laughing", "act": "snap", "of": ["Riya"]}
        self.assertEqual(self.agents._subjects_for(cast, names, 0, turn), ["Riya"],
                         "Maya took it, so Maya is not in it")

    def test_a_selfie_is_of_whoever_took_it(self):
        cast, names = self.session["cast"], ["Maya", "Riya"]
        self.assertEqual(self.agents._subjects_for(cast, names, 0, {"make": "me by the window", "act": "selfie"}),
                         ["Maya"])


class Turns(unittest.TestCase):
    """The act/of fields a character can put on a turn."""

    def test_a_turn_says_what_it_is_making_and_who_is_in_it(self):
        turn = cast_talk.parse_turn('{"say": "hold still", "to": "Riya", "make": "a candid", "act": "snap", "of": ["Riya"]}')
        self.assertEqual((turn["act"], turn["of"]), ("snap", ["Riya"]))

    def test_an_act_without_anything_to_make_is_dropped(self):
        turn = cast_talk.parse_turn('{"say": "hi", "to": "all", "act": "selfie"}')
        self.assertNotIn("act", turn, "an act with nothing to make is noise, not an instruction")

    def test_an_unknown_act_is_dropped_and_the_make_survives(self):
        turn = cast_talk.parse_turn('{"say": "hi", "to": "all", "make": "a photo", "act": "nonsense"}')
        self.assertEqual(turn["make"], "a photo")
        self.assertNotIn("act", turn)

    def test_every_name_in_a_line_is_found_not_only_the_first(self):
        self.assertEqual(cast_talk.mentioned_all("Maya and Riya on a rooftop", ["Maya", "Riya"]), [0, 1])

    def test_a_shared_first_name_matches_nobody(self):
        self.assertEqual(cast_talk.mentioned_all("Riya on the terrace", ["Riya Sharma", "Riya Kapoor"]), [])


if __name__ == "__main__":
    unittest.main()

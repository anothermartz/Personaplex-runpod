"""Run with: python -m unittest discover duo/tests"""
import asyncio
import io
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import server  # noqa: E402
from fake_models import MODEL, Fakes  # noqa: E402

FRAME = server.FRAME_SECONDS


def clip(seconds=2):
    return server.to_wav(bytes(server.RATE * 2 * seconds))


def setup(**changes):
    return {"agents": [{"name": "Paul", "voice": "One", "prompt": "You like cats."},
                       {"name": "Dana", "voice": "Two", "prompt": "You like aliens."}],
            "opening": "Hello there, this is the hotline.", "first": 1, "pause": 0.4,
            "length": "short", **changes}


class CleanLine(unittest.TestCase):
    def test_keeps_only_speech(self):
        for raw, wanted in [
            ("Dana: I *really* mean it. [laughs]", "I really mean it. [laughs]"),
            ("*waves* Hi. *looks around* Who's there?", "Hi. Who's there?"),
            ("**Dana:** Hi.", "Hi."),
            ("Dana: *smiles* Hi.", "Hi."),
            ("“Well, hello.”", "Well, hello."),
            ("<|speaker:3|>Hi.", "Hi."),
            ("One sentence. And then it was cut", "One sentence."),
            ("no end", "no end…"),
            ("Nice 😀 day.\n\nRight?", "Nice day. Right?"),
            ("", ""),
        ]:
            self.assertEqual(server.clean_line(raw, "Dana"), wanted)


class DuoTest(unittest.IsolatedAsyncioTestCase):
    """Drives the conversation directly, faster than real time."""

    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.voices = server.Voices(Path(self.folder.name))
        for name in ("One", "Two"):
            self.voices.save(name, clip(), "Some words.")
        self.fakes = Fakes(think=0, speed=1000)
        self.models_server = TestServer(self.fakes.app())
        await self.models_server.start_server()
        self.http = aiohttp.ClientSession()
        url = str(self.models_server.make_url("")).rstrip("/")
        self.models = server.Models(self.http, url, MODEL, url)
        self.duo = None
        self.spoke, self.events = [], []

    async def asyncTearDown(self):
        if self.duo:
            self.duo.close()
        await self.http.close()
        await self.models_server.close()
        self.folder.cleanup()

    def begin(self, **changes):
        self.duo = server.Duo(self.models, self.voices, setup(**changes))

    async def run_until(self, test, limit=3000):
        for _ in range(limit):
            if test():
                return
            frame = self.duo.tick()
            self.assertEqual(len(frame), 2 + server.FRAME_BYTES)
            self.spoke.append(frame[0])
            self.events += self.duo.events
            self.duo.events = []
            await asyncio.sleep(0.001)
        self.fail("it never happened")

    def said(self):
        return [entry["agent"] for entry in self.duo.history]

    async def test_they_take_turns_with_the_pause_asked_for(self):
        self.begin(pause=0.8)
        await self.run_until(lambda: len(self.duo.history) == 5)
        self.assertEqual(self.said(), [1, 0, 1, 0, 1])
        self.assertEqual(self.duo.history[0]["text"], setup()["opening"])
        # Between two turns there is at least the pause, and not much more: the next was ready.
        gaps, gap = [], 0
        for who in self.spoke[self.spoke.index(1):]:
            if who == server.NOBODY:
                gap += 1
            elif gap:
                gaps.append(gap * FRAME)
                gap = 0
        self.assertEqual(len(gaps), 4)
        for gap in gaps:
            self.assertAlmostEqual(gap, 0.8, delta=0.17)
        # All of the text is shown, once.
        shown = " ".join(e["text"] for e in self.events if e["type"] == "text" and e["turn"] == 2)
        self.assertEqual(shown, self.duo.history[1]["text"])
        # Each one is told who they are, and sees the other's lines as the user's.
        paul = self.fakes.chats[0]["messages"]
        self.assertIn("You are Paul", paul[0]["content"])
        self.assertNotIn("aliens", paul[0]["content"])
        self.assertEqual(paul[1:], [{"role": "user", "content": setup()["opening"]}])
        for body in self.fakes.chats:
            roles = [m["role"] for m in body["messages"][1:]]
            self.assertEqual(roles, ["user", "assistant"] * (len(roles) // 2) + ["user"])
        self.assertTrue(self.fakes.speeches[0]["references"][0]["audio_path"].endswith("Two.wav"))

    async def test_give_floor_interrupts_and_only_keeps_what_was_said(self):
        self.begin()
        await self.run_until(lambda: self.duo.current and self.duo.current.shown == 3)
        self.duo.give_floor(0)
        self.assertEqual(self.duo.history, [{"agent": 1, "text": "Hello there, this…"}])
        await self.run_until(lambda: len(self.duo.history) == 2)
        self.assertEqual(self.said(), [1, 0])

    async def test_requested_line_is_said_next_and_replaces_the_prepared_one(self):
        self.begin()
        await self.run_until(lambda: self.duo.ahead is not None and self.duo.current)
        self.duo.say(1, "Wait, one more thing.")
        self.duo.say(0, "Yes?")
        await self.run_until(lambda: len(self.duo.history) == 4)
        self.assertEqual(self.said(), [1, 1, 0, 1])
        self.assertEqual([e["text"] for e in self.duo.history[1:3]], ["Wait, one more thing.", "Yes?"])

    async def test_new_prompt_mid_chat(self):
        self.begin()
        await self.run_until(lambda: len(self.duo.history) == 4)
        pirate = self.duo.parse_agent({"name": "Paul", "voice": "One", "prompt": "You are a pirate."}, 1)
        asked = len(self.fakes.chats)
        self.duo.start(0, pirate, remember=False)
        await self.run_until(lambda: len(self.duo.history) == 7)
        new = next(c for c in self.fakes.chats[asked:] if "You are Paul" in c["messages"][0]["content"])
        self.assertIn("pirate", new["messages"][0]["content"])
        self.assertEqual([m["role"] for m in new["messages"]], ["system", "user"])
        # Dana still remembers all of it.
        dana = [c for c in self.fakes.chats[asked:] if "You are Dana" in c["messages"][0]["content"]][-1]
        self.assertGreater(len(dana["messages"]), 4)

    async def test_stop_one_then_start_again(self):
        self.begin()
        await self.run_until(lambda: self.duo.ahead is not None and self.duo.current)
        self.duo.stop(0)
        await self.run_until(self.duo.idle)
        self.assertEqual(self.said(), [1])
        self.duo.start(0, self.duo.agents[0], remember=True)
        await self.run_until(lambda: len(self.duo.history) == 3)
        self.assertEqual(self.said(), [1, 0, 1])

    async def test_a_broken_model_stops_both_and_start_recovers(self):
        for broken in ("break_writer", "break_speaker"):
            with self.subTest(broken):
                self.events = []
                self.begin()
                await self.run_until(lambda: self.duo.current)
                setattr(self.fakes, broken, True)
                await self.run_until(lambda: not any(self.duo.running))
                self.assertIn("notice", [e["type"] for e in self.events])
                setattr(self.fakes, broken, False)
                before = len(self.duo.history)
                for agent in (0, 1):
                    self.duo.start(agent, self.duo.agents[agent], remember=True)
                await self.run_until(lambda: len(self.duo.history) == before + 2)
                self.assertEqual(self.said(), [i % 2 ^ 1 for i in range(before + 2)])
                self.duo.close()

    async def test_bad_setups(self):
        for bad in ({"agents": []}, {"pause": "x"}, {"length": "huge"}, {"agents": None},
                    {"agents": [{"voice": "../secret"}] * 2}):
            with self.assertRaises(server.DuoError):
                server.Duo(self.models, self.voices, setup(**bad))


class WebTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.fakes = Fakes(think=0, speed=1000)
        self.models_server = TestServer(self.fakes.app())
        await self.models_server.start_server()
        url = str(self.models_server.make_url("")).rstrip("/")
        self.client = TestClient(TestServer(
            server.make_app(url, MODEL, url, Path(self.folder.name), starters=2)))
        await self.client.start_server()
        for _ in range(200):
            if len((await self.status())["voices"]) == 2:
                break
            await asyncio.sleep(0.05)

    async def asyncTearDown(self):
        await self.client.close()
        await self.models_server.close()
        self.folder.cleanup()

    async def status(self):
        return await (await self.client.get("/api/status")).json()

    async def test_voices(self):
        status = await self.status()
        self.assertEqual(status, {"writer": True, "speaker": True, "voices": ["Voice 1", "Voice 2"]})
        invented = await (await self.client.post("/api/new-voice")).read()
        with wave.open(io.BytesIO(invented)) as file:
            self.assertEqual(file.getframerate(), server.RATE)

        def form(name, data):
            body = aiohttp.FormData()
            body.add_field("clip", data, filename="clip.wav")
            body.add_field("name", name)
            body.add_field("text", "Hello.")
            return body
        self.assertEqual((await self.client.post("/api/voices", data=form("../Zoë", invented))).status, 200)
        self.assertIn("Zoë", (await self.status())["voices"])
        for name, data in (("zoë", invented), ("", invented), ("Long", clip(31)), ("Bad", b"no")):
            self.assertEqual((await self.client.post("/api/voices", data=form(name, data))).status, 400)
        self.assertEqual((await self.client.delete("/api/voices/Zo%C3%AB")).status, 200)
        self.assertEqual((await self.client.delete("/api/voices/Zo%C3%AB")).status, 400)
        self.assertEqual((await self.client.get("/api/voices/..%2Fx")).status, 400)

    async def test_conversation_over_the_web(self):
        body = setup()
        for i, agent in enumerate(body["agents"]):
            agent["voice"] = f"Voice {i + 1}"
        async with self.client.ws_connect("/api/duo") as ws:
            await ws.send_json(body)
            self.assertEqual(await ws.receive_json(), {"type": "live"})
            seen, sound = set(), 0
            while "text" not in seen or not sound:
                message = await ws.receive(timeout=10)
                if message.type == aiohttp.WSMsgType.BINARY:
                    sound += message.data[0] == 1
                else:
                    seen.add(message.json()["type"])
            async with self.client.ws_connect("/api/duo") as second:
                await second.send_json(body)
                self.assertEqual((await second.receive_json())["type"], "error")
            await ws.send_str("nonsense")
            await ws.send_json({"type": "stop", "agents": [0, 1]})
            while True:
                message = await ws.receive(timeout=10)
                if message.type == aiohttp.WSMsgType.TEXT and message.json()["type"] == "running":
                    self.assertEqual(message.json()["agents"], [False, False])
                    break


if __name__ == "__main__":
    unittest.main()

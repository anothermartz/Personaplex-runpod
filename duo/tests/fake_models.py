"""Stand-ins for Ollama and SGLang-Omni, to try the page without a GPU.

    python duo/tests/fake_models.py     (then: python duo/server.py --voices /tmp/voices)
Each character "speaks" in a tone of its own. Lines name who wrote them and how much they remember.
"""
import asyncio
import math
import struct

from aiohttp import web

MODEL = "gemma4:31b-it-qat"
RATE = 44100


class Fakes:
    def __init__(self, think=0.3, speed=5.0, chars_per_second=14):
        self.think, self.speed, self.chars_per_second = think, speed, chars_per_second
        self.chats, self.speeches = [], []
        self.break_writer = self.break_speaker = False

    async def ps(self, _):
        return web.json_response({"models": [{"name": MODEL, "model": MODEL}]})

    async def chat(self, request):
        body = await request.json()
        self.chats.append(body)
        if self.break_writer:
            return web.json_response({"error": "broken"}, status=500)
        await asyncio.sleep(self.think)
        name = body["messages"][0]["content"].split(",")[0].removeprefix("You are ")
        line = f"{name}: *smiles* This is line {len(self.chats)} from {name}. [laughs] It is a fine day."
        return web.json_response({"message": {"role": "assistant", "content": line}})

    async def health(self, _):
        return web.json_response({"status": "ok"})

    async def speech(self, request):
        body = await request.json()
        self.speeches.append(body)
        if self.break_speaker:
            return web.json_response({"error": "broken"}, status=500)
        answer = web.StreamResponse(headers={
            "Content-Type": "audio/pcm", "X-Sample-Rate": str(RATE), "X-Channels": "1",
            "X-Bit-Depth": "16"})
        await answer.prepare(request)
        voice = (body.get("references") or [{"audio_path": "none"}])[0]["audio_path"]
        pitch = 180 + sum(voice.encode()) % 7 * 40
        seconds = len(body["input"]) / self.chars_per_second
        step = RATE // 5
        for start in range(0, round(seconds * RATE), step):
            await asyncio.sleep(0.2 / self.speed)
            await answer.write(b"".join(
                struct.pack("<h", round(9000 * math.sin(2 * math.pi * pitch * n / RATE)))
                for n in range(start, start + step)))
        return answer

    def app(self):
        app = web.Application()
        app.router.add_get("/api/ps", self.ps)
        app.router.add_post("/api/chat", self.chat)
        app.router.add_get("/health", self.health)
        app.router.add_post("/v1/audio/speech", self.speech)
        return app


if __name__ == "__main__":
    async def main():
        runner = web.AppRunner(Fakes().app())
        await runner.setup()
        for port in (11434, 8000):
            await web.TCPSite(runner, "127.0.0.1", port).start()
        await asyncio.Event().wait()
    asyncio.run(main())

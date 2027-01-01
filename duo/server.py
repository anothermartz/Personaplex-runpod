"""Two characters talking to each other, taking turns, streamed to one listener.

A language model (Gemma 4, served by Ollama) writes each line and a speech model (Fish Audio
Drama 3, served by SGLang-Omni) says it. This server decides whose turn it is, prepares the next
line while the current one plays, and sends the sound to the browser at the speed it plays.

WebSocket protocol of /api/duo:
  client -> server, JSON:
    {"agents": [{"name", "voice", "prompt"}, {...}], "opening": str, "first": 0 | 1,
     "pause": seconds, "length": "short" | "medium" | "long"}   (once)
    {"type": "stop", "agents": [0, 1]}   (either or both)
    {"type": "start", "agents": [{"index", "name", "voice", "prompt", "remember"}, ...]}
    {"type": "say", "agent": 0 | 1, "text": str}
    {"type": "floor", "agent": 0 | 1}   (the other one stops talking and this one speaks)
    {"type": "pace", "pause": seconds, "length": str}
  server -> client:
    JSON {"type": "live" | "running" | "text" | "thinking" | "notice" | "error", ...}
    binary: 16-bit number of who speaks (0, 1, or 2 for nobody), then 80 ms of 16-bit PCM,
    44.1 kHz mono
"""
import argparse
import asyncio
from collections import deque
import io
import json
import logging
import os
from pathlib import Path
import re
import time
import wave

import aiohttp
from aiohttp import web

logger = logging.getLogger("duo")

RATE = 44100
FRAME_SECONDS = 0.08
FRAME_BYTES = round(RATE * FRAME_SECONDS) * 2
NOBODY = 2
LEAD_SECONDS = 0.5  # how far ahead of real time to send, to absorb network hiccups
READY_SECONDS = 0.6  # sound a line needs before it starts, unless it is already complete
CHARS_PER_SECOND = 14
SPEECH_TOKENS_PER_SECOND = 21.5
MAX_PROMPT_CHARS = 4000
MAX_LINE_CHARS = 1000
HISTORY_LINES = 80
HISTORY_CHARS = 16000
MAX_CLIP_SECONDS = 30
STARTER_VOICES = 4
LENGTHS = {
    "short": ("Say one or two short sentences.", 120),
    "medium": ("Say one to four sentences, as the moment calls for.", 220),
    "long": ("You may talk for a while, up to about eight sentences, when you have a lot to say.",
             450),
}
# One sentence on purpose: without a reference voice, Drama 3 can get stuck after a full stop.
AUDITION = ("Well, I was going to tell you about it yesterday, but then the phone rang, "
            "and honestly, by the time I hung up, I had completely forgotten what I wanted to say.")


class DuoError(Exception):
    """A problem to show to the user as is."""


# --- Voices: a short clip plus the words said in it ---

class Voices:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def names(self) -> list[str]:
        return sorted((path.stem for path in self.folder.glob("*.wav")
                       if path.with_suffix(".txt").exists()), key=str.lower)

    def reference(self, name: str) -> dict:
        if name not in self.names():
            raise DuoError(f"The voice “{name}” was not found on the server.")
        path = self.folder / f"{name}.wav"
        return {"audio_path": str(path.resolve()),
                "text": path.with_suffix(".txt").read_text("utf-8").strip()}

    def save(self, name: str, clip: bytes, text: str) -> str:
        name = re.sub(r"[^\w '-]", "", name).strip()[:40]
        text = " ".join(text.split())[:1000]
        if not name or not text:
            raise DuoError("A voice needs a name and the words said in the clip.")
        if name.lower() in (other.lower() for other in self.names()):
            raise DuoError(f"There is already a voice called “{name}”.")
        try:
            with wave.open(io.BytesIO(clip)) as file:
                seconds = file.getnframes() / file.getframerate()
        except (wave.Error, EOFError, ZeroDivisionError) as err:
            raise DuoError("That clip could not be read.") from err
        if not 1 <= seconds <= MAX_CLIP_SECONDS:
            raise DuoError(f"The clip has to be between 1 and {MAX_CLIP_SECONDS} seconds long.")
        (self.folder / f"{name}.wav").write_bytes(clip)
        (self.folder / f"{name}.txt").write_text(text, "utf-8")
        return name

    def delete(self, name: str) -> None:
        self.reference(name)
        (self.folder / f"{name}.txt").unlink()
        (self.folder / f"{name}.wav").unlink()


def to_wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(pcm)
    return out.getvalue()


# --- The two models ---

class Models:
    def __init__(self, http: aiohttp.ClientSession, llm_url: str, llm: str, tts_url: str):
        self.http, self.llm_url, self.llm, self.tts_url = http, llm_url, llm, tts_url

    async def ready(self) -> dict:
        async def check(url: str, test) -> bool:
            try:
                async with self.http.get(url, timeout=aiohttp.ClientTimeout(total=5)) as answer:
                    return answer.status == 200 and await test(answer)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                return False

        async def healthy(_):
            return True

        async def loaded(answer):
            # /api/ps lists what is in GPU memory, so a model still downloading isn't ready.
            models = (await answer.json())["models"]
            return any(self.llm in (model.get("name"), model.get("model")) for model in models)

        writer, speaker = await asyncio.gather(
            check(f"{self.llm_url}/api/ps", loaded), check(f"{self.tts_url}/health", healthy))
        return {"writer": writer, "speaker": speaker}

    async def write(self, messages: list[dict], max_tokens: int) -> str:
        body = {
            "model": self.llm, "messages": messages, "stream": False, "think": False,
            "keep_alive": -1,
            "options": {"num_ctx": 8192, "num_predict": max_tokens, "temperature": 1.0,
                        "top_p": 0.95, "top_k": 64},
        }
        async with self.http.post(f"{self.llm_url}/api/chat", json=body) as answer:
            if answer.status != 200:
                logger.error("writer: %s %s", answer.status, (await answer.text())[:500])
                raise DuoError("The model that writes the lines gave an error.")
            return (await answer.json())["message"]["content"]

    async def speak(self, text: str, reference: dict | None):
        """Yield PCM as it is generated."""
        seconds = len(text) / CHARS_PER_SECOND
        body = {
            "input": text, "stream": True, "response_format": "pcm",
            # Generous, but it stops a voice that never finds the end of its line.
            "max_new_tokens": min(2048, round(SPEECH_TOKENS_PER_SECOND * (4 + 2.5 * seconds))),
        }
        if reference is not None:
            body["references"] = [reference]
        async with self.http.post(f"{self.tts_url}/v1/audio/speech", json=body) as answer:
            if answer.status != 200:
                logger.error("speaker: %s %s", answer.status, (await answer.text())[:500])
                raise DuoError("The model that speaks the lines gave an error.")
            found = tuple(int(answer.headers.get(name, default)) for name, default in (
                ("X-Sample-Rate", RATE), ("X-Channels", 1), ("X-Bit-Depth", 16)))
            if found != (RATE, 1, 16):
                raise DuoError(f"The speech model sent an unexpected sound format: {found}.")
            async for chunk in answer.content.iter_any():
                yield chunk


def clean_line(text: str, name: str) -> str:
    """Keep only what should be said aloud, plus short cues such as [laughs]."""
    text = re.sub(rf"^[\s*]*{re.escape(name)}[\s*]*:[\s*]*(?=\S)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]*>", "", text)  # also keeps out the speech model's own control tags
    text = re.sub(r"\[[^\]]{31,}\]", "", text)
    # A stage direction such as *smiles* goes, while a *stressed* word inside a sentence stays.
    text = re.sub(r"(^|[.?!…\]]\s+)\*[a-z][^*]*\*\s*", r"\1", text)
    text = re.sub(r"[*_#`]|[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", text)
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    if text and text[-1] not in ".?!…]\"”'":
        # It ran out of room: drop the unfinished sentence, if there is a finished one.
        end = max(text.rfind(mark) for mark in ".?!…")
        text = text[:end + 1] if end > 0 else text + "…"
    return text


# --- The conversation ---

class Turn:
    """One line: first written, then spoken. Runs by itself from the moment it is made."""

    def __init__(self, number: int, agent: int, line: str | None):
        self.number, self.agent, self.line = number, agent, line
        self.text = line or ""
        self.pcm = bytearray()
        self.played = 0  # bytes
        self.shown = 0  # words
        self.done = False
        self.waited_for = False  # the page was told that everyone is waiting for this line
        self.error: str | None = None
        self.task: asyncio.Task | None = None

    def ready(self) -> bool:
        return self.done or len(self.pcm) >= READY_SECONDS * RATE * 2

    def words(self) -> list[str]:
        return self.text.split()

    def progress(self) -> float:
        """How much of the line was said so far, from 0 to 1."""
        total = len(self.pcm)
        if not self.done:
            total = max(total, len(self.text) / CHARS_PER_SECOND * RATE * 2)
        return min(1.0, self.played / total) if total else 1.0


class Duo:
    """Whose turn it is and what comes next. `tick` gives the next 80 ms."""

    def __init__(self, models: Models, voices: Voices, setup: dict):
        self.models, self.voices = models, voices
        try:
            self.agents = [self.parse_agent(agent, i + 1)
                           for i, agent in enumerate(setup["agents"])]
            if len(self.agents) != 2:
                raise DuoError("Exactly two characters are needed.")
            self.floor: int | None = 1 if setup.get("first") == 1 else 0
            self.set_pace(setup)
            opening = str(setup.get("opening") or "").strip()[:MAX_LINE_CHARS]
        except (KeyError, TypeError, ValueError, AttributeError) as err:
            raise DuoError("The page sent an invalid setup. Reload it and try again.") from err
        self.lines: deque[tuple[int, str]] = deque()
        if opening:
            self.lines.append((self.floor, opening))
            self.floor = None
        self.running = [True, True]
        self.history: list[dict] = []
        self.since = [0, 0]  # where each one's memory of the conversation begins
        self.current: Turn | None = None
        self.ahead: Turn | None = None
        self.quiet = float("inf")  # seconds since somebody spoke
        self.count = 0
        self.events: list[dict] = []

    def parse_agent(self, agent: dict, number: int) -> dict:
        name = str(agent.get("name") or f"Agent {number}").strip()[:40]
        prompt = str(agent.get("prompt") or "").strip()
        if len(prompt) > MAX_PROMPT_CHARS:
            raise DuoError(f"{name}'s prompt is longer than {MAX_PROMPT_CHARS} characters.")
        voice = str(agent.get("voice") or "")
        self.voices.reference(voice)
        return {"name": name, "prompt": prompt, "voice": voice}

    def set_pace(self, pace: dict) -> None:
        length = pace.get("length", "medium")
        if length not in LENGTHS:
            raise ValueError("unknown length")
        self.pause = min(max(float(pace.get("pause", 0.6)), 0.0), 5.0)
        self.length = length

    # What the listener can do

    def say(self, agent: int, line: str) -> None:
        if not self.running[agent]:
            raise DuoError(f"{self.agents[agent]['name']} is stopped. Start them first.")
        if line.strip():
            self.drop_ahead()
            self.lines.append((agent, line.strip()[:MAX_LINE_CHARS]))

    def give_floor(self, agent: int) -> None:
        if not self.running[agent]:
            raise DuoError(f"{self.agents[agent]['name']} is stopped. Start them first.")
        self.lines.clear()
        self.drop_ahead()
        if self.current and self.current.agent == agent:
            return  # already speaking
        self.cut()
        self.floor = agent

    def stop(self, agent: int) -> None:
        self.running[agent] = False
        self.drop_ahead()
        self.lines = deque(item for item in self.lines if item[0] != agent)
        if self.floor == agent:
            self.floor = None
        if self.current and self.current.agent == agent:
            self.cut()

    def start(self, agent: int, setup: dict, remember: bool) -> None:
        changed = setup != self.agents[agent]
        if changed or not remember:
            self.drop_ahead()
            if self.current and self.current.agent == agent:
                self.cut()
                self.floor = agent  # they were talking, so they go on as who they are now
            self.agents[agent] = setup
        if not remember:
            # Somebody new still hears the last thing the other one said, to have a way in.
            last = len(self.history) - 1
            heard = last >= 0 and self.history[last]["agent"] != agent
            self.since[agent] = last if heard else last + 1
        self.running[agent] = True

    def drop_ahead(self) -> None:
        """Forget the prepared line, because something changed. A requested line is kept."""
        turn, self.ahead = self.ahead, None
        if turn is not None:
            turn.task.cancel()
            if turn.line is not None:
                self.lines.appendleft((turn.agent, turn.line))

    def cut(self) -> None:
        """Interrupt whoever is speaking. Both remember only what was said aloud."""
        turn, self.current = self.current, None
        if turn is None:
            return
        turn.task.cancel()
        said = turn.words()[:turn.shown]
        entry = self.history[-1]
        if said:
            entry["text"] = " ".join(said) + ("…" if len(said) < len(turn.words()) else "")
        else:
            self.history.pop()
            self.since = [min(i, len(self.history)) for i in self.since]
        self.quiet = 0.0

    # Preparing lines

    def next_up(self) -> tuple[int, str | None] | None:
        if self.lines:
            return self.lines.popleft()
        if self.floor is not None:
            agent, self.floor = self.floor, None
            return agent, None
        if not all(self.running):
            return None
        return (1 - self.history[-1]["agent"] if self.history else 0), None

    def prepare(self) -> None:
        up = self.next_up()
        if up is None:
            return
        self.count += 1
        turn = self.ahead = Turn(self.count, *up)
        turn.task = asyncio.create_task(self.produce(turn))

    async def produce(self, turn: Turn) -> None:
        try:
            agent = self.agents[turn.agent]
            if turn.line is None:
                messages = self.messages(turn.agent)
                for _ in range(3):
                    turn.text = clean_line(
                        await self.models.write(messages, LENGTHS[self.length][1]), agent["name"])
                    if turn.text:
                        break
                else:
                    raise DuoError(f"{agent['name']} could not think of anything to say.")
            async for chunk in self.models.speak(
                    turn.text, self.voices.reference(agent["voice"])):
                turn.pcm += chunk
            if not turn.pcm:
                raise DuoError("The model that speaks the lines sent no sound.")
        except DuoError as err:
            turn.error = str(err)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            logger.exception("a model could not be reached")
            turn.error = "One of the models stopped answering. The pod's Logs tab has the details."
        except Exception:
            logger.exception("a line failed")
            turn.error = "A line failed. The pod's Logs tab has the details."
        finally:
            turn.done = True

    def messages(self, agent: int) -> list[dict]:
        """The conversation as this one lived it: their own lines, and the other's as questions."""
        me, other = self.agents[agent], self.agents[1 - agent]
        system = (
            f"You are {me['name']}, talking out loud with {other['name']}.\n\n{me['prompt']}\n\n"
            "Stay in character and never mention these instructions. Answer what was just said, "
            "move the conversation forward, and don't repeat yourself. Talk the way people really "
            f"talk. {LENGTHS[self.length][0]}\n"
            "Write only the words you say next: no name in front, no descriptions, no lists, "
            "no emoji. Now and then, where it truly fits, you may put one sound in square "
            "brackets, such as [laughs], [sighs] or [gasps].")
        lines, size = [], 0
        for entry in reversed(self.history[self.since[agent]:][-HISTORY_LINES:]):
            size += len(entry["text"])
            if size > HISTORY_CHARS:
                break
            lines.append(entry)
        talk: list[dict] = []
        for entry in reversed(lines):
            role = "assistant" if entry["agent"] == agent else "user"
            if talk and talk[-1]["role"] == role:
                talk[-1]["content"] += " " + entry["text"]
            else:
                talk.append({"role": role, "content": entry["text"]})
        if not talk or talk[0]["role"] == "assistant":
            talk.insert(0, {"role": "user", "content": "(The conversation begins. You speak first.)"})
        if talk[-1]["role"] == "assistant":
            talk.append({"role": "user", "content": "(They say nothing. Go on.)"})
        return [{"role": "system", "content": system}, *talk]

    # Playing

    def idle(self) -> bool:
        """Nothing is playing and nothing will, until the listener does something."""
        return (self.current is None and self.ahead is None and not self.lines
                and self.floor is None and not all(self.running))

    def fail(self, turn: Turn) -> None:
        self.events.append({"type": "notice", "message":
                            f"{turn.error} Press “Start both” to try again."})
        self.running = [False, False]
        self.lines.clear()
        self.floor = None
        if turn.line is not None and not turn.pcm:
            self.lines.append((turn.agent, turn.line))
        elif not turn.pcm:
            self.floor = turn.agent  # still owes a line, once they are started again
        self.events.append({"type": "running", "agents": self.running})

    def tick(self) -> bytes:
        if self.current is None:
            self.quiet += FRAME_SECONDS
            if self.ahead is None and any(self.running):
                self.prepare()
            turn = self.ahead
            if turn is not None and turn.ready() and self.quiet >= self.pause:
                self.ahead = None
                if turn.error and not turn.pcm:
                    self.fail(turn)
                else:
                    self.current = turn
                    self.history.append({"agent": turn.agent, "text": turn.text})
            elif turn is not None and self.quiet >= self.pause:
                if not turn.waited_for:
                    turn.waited_for = True
                    self.events.append({"type": "thinking", "agent": turn.agent})
        turn = self.current
        if turn is None:
            return NOBODY.to_bytes(2, "little") + bytes(FRAME_BYTES)

        sound = bytes(turn.pcm[turn.played:turn.played + FRAME_BYTES])
        if len(sound) < FRAME_BYTES and not turn.done:
            sound = b""  # the GPU is behind: a short gap rather than half a frame
        turn.played += len(sound)
        words = turn.words()
        over = turn.done and turn.played >= len(turn.pcm)
        shown = len(words) if over else max(turn.shown, round(turn.progress() * len(words)))
        if shown > turn.shown:
            self.events.append({"type": "text", "agent": turn.agent, "turn": turn.number,
                                "text": " ".join(words[turn.shown:shown])})
            turn.shown = shown
        speaker = turn.agent
        if over:
            self.current, self.quiet = None, 0.0
            if turn.error:
                self.drop_ahead()
                self.fail(turn)
        elif turn.done and self.ahead is None:
            self.prepare()  # the next line, while this one plays
        return speaker.to_bytes(2, "little") + sound.ljust(FRAME_BYTES, b"\0")

    def close(self) -> None:
        for turn in (self.current, self.ahead):
            if turn is not None:
                turn.task.cancel()


def which(value) -> int:
    return 1 if value == 1 else 0


def command(duo: Duo, message: dict) -> None:
    kind = message["type"]
    if kind == "say":
        duo.say(which(message["agent"]), str(message["text"]))
    elif kind == "floor":
        duo.give_floor(which(message["agent"]))
    elif kind == "pace":
        duo.set_pace(message)
    elif kind == "stop":
        for agent in message["agents"]:
            duo.stop(which(agent))
    elif kind == "start":
        # Check them all first, so that starting both is all or nothing.
        parsed = [(which(agent["index"]), duo.parse_agent(agent, which(agent["index"]) + 1),
                   agent.get("remember") is not False) for agent in message["agents"]]
        for agent, setup, remember in parsed:
            duo.start(agent, setup, remember)
    if kind in ("stop", "start"):
        duo.events.append({"type": "running", "agents": list(duo.running)})


async def converse(ws: web.WebSocketResponse, duo: Duo) -> None:
    changed = asyncio.Event()
    closed = False

    async def listen() -> None:
        nonlocal closed
        try:
            async for message in ws:
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    command(duo, json.loads(message.data))
                except DuoError as err:
                    duo.events.append({"type": "notice", "message": str(err)})
                except (KeyError, TypeError, ValueError, AttributeError):
                    logger.warning("ignored an invalid command from the page")
                changed.set()
        finally:
            closed = True
            changed.set()

    async def report() -> None:
        events, duo.events = duo.events, []
        for event in events:
            await ws.send_json(event)

    listener = asyncio.create_task(listen())
    try:
        await ws.send_json({"type": "live"})
        due = time.monotonic() - LEAD_SECONDS
        while not closed:
            await report()
            if not any(duo.running) or duo.idle():
                changed.clear()
                await changed.wait()
                due = time.monotonic() - LEAD_SECONDS
                continue
            frame = duo.tick()
            await ws.send_bytes(frame)
            due += FRAME_SECONDS
            now = time.monotonic()
            due = max(due, now - LEAD_SECONDS)
            await asyncio.sleep(max(0.0, due - now))
    finally:
        duo.close()
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


# --- Web server ---

def make_app(llm_url: str, llm: str, tts_url: str, voice_folder: Path,
             starters: int = STARTER_VOICES) -> web.Application:
    app = web.Application(client_max_size=20 * 1024 * 1024)
    voices = Voices(voice_folder)
    busy = asyncio.Lock()  # one conversation at a time
    state: dict = {}

    async def audition() -> bytes:
        pcm = bytearray()
        async for chunk in state["models"].speak(AUDITION, None):
            pcm += chunk
        if len(pcm) < RATE * 2:
            raise DuoError("The speech model sent no voice. Please try again.")
        return to_wav(bytes(pcm[:MAX_CLIP_SECONDS * RATE * 2]))

    async def make_starters() -> None:
        """A new drive has no voices, so let the speech model invent a few."""
        try:
            while not (await state["models"].ready())["speaker"]:
                await asyncio.sleep(3)
            for number in range(1, starters + 1):
                if len(voices.names()) >= starters:
                    break
                if f"Voice {number}" not in voices.names():
                    voices.save(f"Voice {number}", await audition(), AUDITION)
        except DuoError as err:
            logger.error("could not make the first voices: %s", err)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            logger.exception("could not make the first voices")

    async def lifespan(_):
        timeout = aiohttp.ClientTimeout(total=None, connect=10, sock_read=120)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            state["models"] = Models(http, llm_url, llm, tts_url)
            task = asyncio.create_task(make_starters()) if not voices.names() else None
            yield
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    @web.middleware
    async def errors(request, handler):
        try:
            return await handler(request)
        except DuoError as err:
            return web.json_response({"message": str(err)}, status=400)

    async def page(_):
        return web.FileResponse(Path(__file__).with_name("index.html"),
                                headers={"Cache-Control": "no-cache"})

    async def status(_):
        return web.json_response({**await state["models"].ready(), "voices": voices.names()})

    async def voice_clip(request):
        return web.FileResponse(voices.reference(request.match_info["name"])["audio_path"],
                                headers={"Cache-Control": "no-cache"})

    async def new_voice(_):
        """An invented voice to listen to. It is only kept when the page sends it back."""
        if busy.locked():
            raise DuoError("End the conversation first.")
        return web.Response(body=await audition(), content_type="audio/wav")

    async def save_voice(request):
        form = await request.post()
        clip = form.get("clip")
        if not isinstance(clip, web.FileField):
            raise DuoError("The clip is missing.")
        text = AUDITION if form.get("invented") == "yes" else str(form.get("text") or "")
        name = voices.save(str(form.get("name") or ""), clip.file.read(), text)
        return web.json_response({"name": name})

    async def delete_voice(request):
        if busy.locked():
            raise DuoError("End the conversation first.")
        voices.delete(request.match_info["name"])
        return web.json_response({})

    async def socket(request):
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        try:
            try:
                setup = await ws.receive_json(timeout=30)
            except (TypeError, ValueError, asyncio.TimeoutError):
                return ws
            if busy.locked():
                raise DuoError("Another conversation is running on this pod. End it first.")
            async with busy:
                if not all((await state["models"].ready()).values()):
                    raise DuoError("The models are still loading. Try again in a minute.")
                await converse(ws, Duo(state["models"], voices, setup))
        except DuoError as err:
            if not ws.closed:
                await ws.send_json({"type": "error", "message": str(err)})
        except (ConnectionError, aiohttp.ClientConnectionError):
            pass  # the listener left
        except Exception:
            logger.exception("the conversation failed")
            if not ws.closed:
                await ws.send_json({"type": "error", "message":
                                    "The conversation stopped because of a server error. "
                                    "The pod's Logs tab has the details."})
        finally:
            await ws.close()
        return ws

    app.middlewares.append(errors)
    app.cleanup_ctx.append(lifespan)
    app.router.add_get("/", page)
    app.router.add_get("/api/status", status)
    app.router.add_get("/api/voices/{name}", voice_clip)
    app.router.add_delete("/api/voices/{name}", delete_voice)
    app.router.add_post("/api/new-voice", new_voice)
    app.router.add_post("/api/voices", save_voice)
    app.router.add_get("/api/duo", socket)
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8998)
    parser.add_argument("--llm-url", default="http://127.0.0.1:11434")
    parser.add_argument("--llm", default=os.environ.get("LLM_MODEL", "gemma4:31b-it-qat"))
    parser.add_argument("--tts-url", default="http://127.0.0.1:8000")
    parser.add_argument("--voices", type=Path, default=Path("voices"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    web.run_app(make_app(args.llm_url, args.llm, args.tts_url, args.voices),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()

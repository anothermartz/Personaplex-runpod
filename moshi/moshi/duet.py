"""Two PersonaPlex agents talking to each other, streamed to one listener.

Both agents run as two rows of one batch, so they share a single copy of the model weights.
Every frame, each agent hears what the other one said in the previous frame. The browser
only listens: it gets the two voices as separate tracks, plus their text.

WebSocket protocol of /api/duet:
  client -> server, JSON:
    {"agents": [{"name", "voice", "prompt"}, {...}], "opening": str, "first": 0 | 1,
     "auto_turns": bool, "turn_limit": seconds}   (once)
    {"type": "stop", "agents": [0, 1]}   (either or both)
    {"type": "start", "agents": [{"index", "name", "voice", "prompt", "remember"}, ...]}
        Also applies a new prompt to an agent that is running. A stopped agent with nothing
        changed carries on where it was, unless "remember" is false.
    {"type": "say", "agent": 0 | 1, "text": str}
    {"type": "floor", "agent": 0 | 1}   (the other one stops talking and this one goes on)
    {"type": "turns", "auto": bool, "limit": seconds}
  server -> client:
    JSON {"type": "status" | "live" | "running" | "text" | "speed" | "notice" | "error", ...}
    binary: one frame of agent 0 then one frame of agent 1, 16-bit PCM, 24 kHz mono each
"""
import asyncio
from collections import deque
import json
from pathlib import Path
import time

import aiohttp
from aiohttp import web
import torch

from .utils.logging import setup_logger

logger = setup_logger(__name__)

PAD = 3  # text token while no word starts
WORD_START = 0  # text token right before a word
FRAME_SECONDS = 0.08
# How far ahead of real time to generate, to absorb network and GPU hiccups.
LEAD_SECONDS = 0.5
# Pace of the lines an agent is made to say.
FRAMES_PER_CHAR = 0.9
FRAMES_PER_BREAK = 4
# A bit more random than one agent talking to a person (0.7): two agents easily end up in a loop.
TEXT_TEMPERATURE = 0.9
# What an agent is made to begin with when nobody takes the floor.
NUDGES = ["Okay, but", "You know what?", "Let me tell you", "Well, I think"]
MAX_LINE_WAIT = 75  # frames a line waits for the agent to finish its sentence, 6 seconds
MAX_PROMPT_CHARS = 1000
MAX_LINE_CHARS = 300


class DuetError(Exception):
    """A problem to show to the user as is."""


def list_voices(voice_prompt_dir: str | None) -> list[str]:
    if voice_prompt_dir is None:
        return []
    return sorted(path.name for path in Path(voice_prompt_dir).glob("*.pt"))


def script_line(tokenizer, line: str) -> list[int]:
    """Text tokens, one per frame, that make an agent say `line` at a natural pace."""
    frames: list[int] = []
    for word in line.split():
        tokens = tokenizer.encode(word)
        frames += [WORD_START, *tokens]
        # About 14 characters per second, and a short breath after punctuation.
        length = round(FRAMES_PER_CHAR * len(word)) + (FRAMES_PER_BREAK if word[-1] in ".,;:!?" else 0)
        frames += [PAD] * max(1, length - len(tokens) - 1)
    return frames


def natural_line(tokenizer, line: str) -> list[int]:
    """Like `script_line`, but at the faster pace measured when the model speaks freely.

    Used for nudges. For whole lines it was not more accurate than `script_line`.
    """
    frames, due = [WORD_START], 1.0
    for word in line.split():
        frames += tokenizer.encode(word)
        letters = len(word.rstrip(".,;:!?"))
        pause = 1 if word[-1] in ",;:" else 4 if word[-1] in ".?!" else 0
        due = max(due + 0.435 * letters + 0.7 + pause, len(frames))
        gap = round(due) - len(frames)
        if gap > 0:
            frames += [PAD] * (gap - 1) + [WORD_START]
    if frames[-1] == WORD_START:
        frames[-1] = PAD
    return frames


class TurnKeeper:
    """Passes the floor from one agent to the other, on request or by itself.

    Works on the text, frame by frame. Unless `auto` is on, it only acts on `give_floor`.
    With `auto`, an agent that goes over the limit is held at the end of
    its sentence, or a little later wherever a word ends. It may speak again once the other has
    said a few words and paused, when the other goes over the limit too, or when nobody talks.
    It also tells who to nudge when the other doesn't take the floor, or, with `auto`, when both
    are silent.
    """

    PAUSE = 13  # frames without a word that end a turn, about 1 second
    OVERTIME = 100  # longest wait for the end of a sentence, 8 seconds
    FADE = 8  # frames for the voice to finish the last word before it is silenced
    MIN_WORDS = 4  # words the other one has to say, so that a "Yeah" is not enough
    NUDGE = 16  # frames before the other one is nudged to take the floor
    GIVE_UP = 90  # frames to wait for the other one, 7 seconds
    SILENCE = 50  # frames without a word from anyone before a nudge, 4 seconds

    def __init__(self, auto: bool, limit_seconds: float):
        self.set_auto(auto, limit_seconds)
        self.floor_for: int | None = None  # who was given the floor, until the other is held
        self.frame = 0
        self.began: list[int | None] = [None, None]  # when the current turn began
        self.last_word = [0, 0]
        self.held: int | None = None
        self.held_since = 0
        self.other_words = 0
        self.nudged = False
        self.last_nudge = 0

    def set_auto(self, auto: bool, limit_seconds: float) -> None:
        if getattr(self, "auto", False) and not auto:
            self.held = None  # let go of whoever was being held back
        self.auto = auto
        self.limit = round(limit_seconds / FRAME_SECONDS)

    def give_floor(self, agent: int) -> None:
        if self.held == agent:
            self.held = None
        if self.held is None:
            self.floor_for = agent

    def hold(self, agent: int) -> None:
        self.held, self.held_since = agent, self.frame
        self.other_words, self.nudged = 0, False
        self.began[agent] = None
        self.floor_for = None

    def talking(self, agent: int) -> bool:
        return self.began[agent] is not None

    def update(self, pieces: list[str], running: list[bool]) -> int | None:
        """Take the text of one frame, empty where an agent wrote nothing.

        Returns the agent to nudge, if any.
        """
        self.frame += 1
        for agent, piece in enumerate(pieces):
            if piece:
                if self.began[agent] is None:
                    self.began[agent] = self.frame
                self.last_word[agent] = self.frame
            elif self.frame - self.last_word[agent] >= self.PAUSE:
                self.began[agent] = None
        if not all(running):
            self.held = self.floor_for = None
            return None
        nudge = None
        if self.held is not None:
            other = 1 - self.held
            waited = self.frame - self.held_since
            self.other_words += pieces[other].startswith(" ")
            if not self.talking(other):
                if self.other_words >= self.MIN_WORDS or waited >= self.GIVE_UP:
                    self.held = None
                elif waited >= self.NUDGE and not self.nudged:
                    self.nudged = True
                    nudge = other
        elif self.auto and self.frame - max(*self.last_word, self.last_nudge) >= self.SILENCE:
            nudge = 0 if self.last_word[1] > self.last_word[0] else 1
        if nudge is not None:
            self.last_nudge = self.frame
        if self.floor_for is not None:
            if not pieces[1 - self.floor_for]:  # not in the middle of a word
                self.hold(1 - self.floor_for)
            return nudge
        for agent, piece in enumerate(pieces):
            if not self.auto or agent == self.held or not self.talking(agent):
                continue
            over = self.frame - self.began[agent] - self.limit
            if over >= 0 and (piece.endswith((".", "?", "!")) or
                              (over >= self.OVERTIME and not piece)):
                self.hold(agent)
                break
        return nudge

    def silent(self, agent: int) -> bool:
        return agent == self.held and self.frame - self.held_since >= self.FADE


def parse_agent(agent, number: int, voices: list[str]) -> dict:
    name = str(agent.get("name") or f"Agent {number}").strip()[:40]
    prompt = str(agent.get("prompt") or "").strip()
    if len(prompt) > MAX_PROMPT_CHARS:
        raise DuetError(f"{name}'s prompt is longer than {MAX_PROMPT_CHARS} characters.")
    if agent.get("voice") not in voices:
        raise DuetError(f"{name}'s voice was not found on the server.")
    if name.lower() not in prompt.lower():
        prompt = f"{prompt} Your name is {name}.".strip()
    return {"name": name, "prompt": prompt, "voice": agent["voice"]}


def parse_turn_limit(value) -> float:
    return min(max(float(value), 3.0), 600.0)


def parse_setup(setup, voices: list[str]) -> tuple[list[dict], str, int, TurnKeeper]:
    try:
        agents = [parse_agent(agent, number, voices)
                  for number, agent in enumerate(setup["agents"], start=1)]
        if len(agents) != 2:
            raise DuetError("Exactly two agents are needed.")
        first = 1 if setup.get("first") == 1 else 0
        opening = str(setup.get("opening") or "").strip()[:MAX_LINE_CHARS]
        turns = TurnKeeper(setup.get("auto_turns") is True,
                           parse_turn_limit(setup.get("turn_limit", 10)))
        return agents, opening, first, turns
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        raise DuetError("The page sent an invalid setup. Reload it and try again.") from err


class Duet:
    """The conversation loop. `state` is the ServerState, already switched to two rows."""

    def __init__(self, state, agents: list[dict], opening: str, first: int,
                 turns: TurnKeeper):
        self.state = state
        self.agents = agents
        self.running = [True, True]
        self.turns = turns
        # Text tokens each agent is made to say. Empty means it speaks freely.
        self.scripts: list[deque[int]] = [deque(), deque()]
        # Lines to say once the agent has finished its sentence, and for how long they waited.
        self.lines: list[deque[str]] = [deque(), deque()]
        self.waited = [0, 0]
        self.nudges = 0
        if opening:
            line = script_line(state.text_tokenizer, opening)
            self.scripts[first].extend(line)
            self.scripts[1 - first].extend([PAD] * len(line))  # let the first one finish
        self.heard = torch.zeros(2, 1, state.frame_size, device=state.device)

    def say(self, agent: int, line: str) -> None:
        if not self.running[agent]:
            raise DuetError(f"{self.agents[agent]['name']} is stopped. Start them first.")
        self.lines[agent].append(line)

    def give_floor(self, agent: int) -> None:
        self.scripts[1 - agent].clear()
        self.lines[1 - agent].clear()
        self.turns.give_floor(agent)

    def start_lines(self, texts: list[str]) -> None:
        """Begin the lines that were asked for. Said in the middle of a sentence, they garble."""
        for agent, lines in enumerate(self.lines):
            if not lines or self.scripts[agent]:
                continue
            self.waited[agent] += 1
            if (not self.turns.talking(agent) or texts[agent].endswith((".", "?", "!"))
                    or self.waited[agent] > MAX_LINE_WAIT):
                self.waited[agent] = 0
                self.scripts[agent].extend(
                    script_line(self.state.text_tokenizer, lines.popleft()))

    def nudge(self, agent: int) -> None:
        if not any(self.scripts) and not any(self.lines):
            words = NUDGES[self.nudges % len(NUDGES)]
            self.nudges += 1
            self.scripts[agent].extend(natural_line(self.state.text_tokenizer, words))

    def stop(self, agent: int) -> None:
        """Take an agent out: it says and hears nothing, but keeps its memory."""
        self.running[agent] = False
        self.scripts[agent].clear()
        self.lines[agent].clear()

    def start(self, agent: int, setup: dict, remember: bool) -> None:
        """Bring an agent back, or give it a new prompt or voice, without disturbing the other."""
        if setup != self.agents[agent] or not remember:
            self.load(agent, setup, remember)
            self.agents[agent] = setup
            self.scripts[agent].clear()
            self.lines[agent].clear()
        self.running[agent] = True

    @torch.no_grad()
    def load(self, agent: int, setup: dict, remember: bool) -> None:
        state = self.state
        voice = torch.load(
            Path(state.voice_prompt_dir) / setup["voice"], map_location=state.device,
            weights_only=True,
        )
        tokens = state.encode_system_prompt(setup["prompt"])
        try:
            state.lm_gen.restart_row(
                agent, voice["embeddings"], voice["cache"], tokens, keep_history=remember)
        except ValueError as err:
            raise DuetError(f"{setup['name']}'s prompt is too long. Please shorten it.") from err

    def prefill(self) -> None:
        self.state.mimi.reset_streaming()
        self.state.lm_gen.start_rows()
        for agent, setup in enumerate(self.agents):
            self.load(agent, setup, remember=False)

    @torch.no_grad()
    def step(self) -> tuple[bytes, list[str]] | None:
        """Generate 80 ms of conversation: PCM for both agents, and what each one wrote."""
        state = self.state
        codes = state.mimi.encode(self.heard)
        for row, script in enumerate(self.scripts):
            if not self.running[row]:
                state.lm_gen.force_silence(row)
            elif script:
                state.lm_gen.force_text_token(row, script.popleft())
            elif self.turns.silent(row):
                state.lm_gen.force_silence(row)
            elif self.turns.held == row:
                state.lm_gen.force_text_token(row, PAD)
        tokens = state.lm_gen.step(codes)
        if tokens is None:
            return None
        pcm = state.mimi.decode(tokens[:, 1:9])
        for row in range(2):
            if not self.running[row]:
                pcm[row] = 0
        self.heard = pcm.flip(0)
        for row in range(2):
            if not self.running[row]:
                self.heard[row] = 0
        samples = (pcm[:, 0].float().clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()
        texts = []
        for row, token in enumerate(tokens[:, 0, 0].tolist()):
            silent = token in (PAD, WORD_START) or not self.running[row]
            piece = "" if silent else state.text_tokenizer.id_to_piece(token)
            texts.append(piece.replace("▁", " "))
        # A line it was asked to say is never cut off.
        nudge = self.turns.update(
            ["" if self.scripts[row] else texts[row] for row in range(2)], self.running)
        self.start_lines(texts)
        if nudge is not None:
            self.nudge(nudge)
        return samples.tobytes(), texts


async def handle_duet(state, request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    try:
        try:
            setup = await ws.receive_json(timeout=30)
        except (TypeError, ValueError, asyncio.TimeoutError):
            return ws
        agents, opening, first, turns = parse_setup(setup, list_voices(state.voice_prompt_dir))
        if not state.lm_gen.pin_system_prompt:
            raise DuetError("Two-agent chat needs the server to run with --pin-system-prompt.")
        if state.lock.locked():
            raise DuetError("Another conversation is running on this pod. End it first.")
        async with state.lock:
            await _run(state, ws, agents, opening, first, turns)
    except DuetError as err:
        if not ws.closed:
            await ws.send_json({"type": "error", "message": str(err)})
    except (ConnectionError, aiohttp.ClientConnectionError):
        pass  # the listener left
    except Exception:
        logger.exception("two-agent chat failed")
        if not ws.closed:
            await ws.send_json({
                "type": "error",
                "message": "The conversation stopped because of a server error. "
                           "The pod's Logs tab has the details.",
            })
    finally:
        await ws.close()
    logger.info("two-agent chat ended")
    return ws


async def _run(state, ws, agents, opening, first, turns) -> None:
    await ws.send_json({"type": "status", "message": "Getting both agents ready. "
                        "The first time takes a little longer."})
    await asyncio.sleep(0.05)  # let the message go out, the next steps block the event loop
    try:
        state.set_batch_size(2)
        duet = Duet(state, agents, opening, first, turns)
        duet.prefill()
        solo_temperature = state.lm_gen.temp_text
    except torch.cuda.OutOfMemoryError as err:
        raise DuetError("This GPU doesn't have enough memory for two agents. "
                        "Use one with at least 24 GB.") from err

    changed = asyncio.Event()  # something happened while both agents were stopped
    closed = False

    async def handle(command) -> None:
        kind = command["type"]
        if kind == "say":
            duet.say(1 if command["agent"] == 1 else 0, str(command["text"])[:MAX_LINE_CHARS])
            return
        if kind == "floor":
            agent = 1 if command["agent"] == 1 else 0
            if not all(duet.running):
                raise DuetError("Both agents have to be running to pass the floor.")
            duet.give_floor(agent)
            return
        if kind == "turns":
            duet.turns.set_auto(command["auto"] is True, parse_turn_limit(command["limit"]))
            return
        try:
            if kind == "stop":
                for agent in command["agents"]:
                    duet.stop(1 if agent == 1 else 0)
            elif kind == "start":
                voices = list_voices(state.voice_prompt_dir)
                setups = [(1 if agent["index"] == 1 else 0, agent) for agent in command["agents"]]
                # Check them all first, so that starting both is all or nothing.
                parsed = [(i, parse_agent(agent, i + 1, voices), agent.get("remember") is not False)
                          for i, agent in setups]
                for i, agent, remember in parsed:
                    duet.start(i, agent, remember)
        finally:
            changed.set()
            await ws.send_json({"type": "running", "agents": duet.running})

    async def listen() -> None:
        nonlocal closed
        try:
            async for message in ws:
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    await handle(json.loads(message.data))
                except DuetError as err:
                    await ws.send_json({"type": "notice", "message": str(err)})
                except (KeyError, TypeError, ValueError, AttributeError):
                    logger.warning("ignored an invalid command from the page")
        finally:
            closed = True
            changed.set()

    listener = asyncio.create_task(listen())
    state.lm_gen.temp_text = TEXT_TEMPERATURE
    try:
        logger.info(f"two-agent chat started: {agents[0]['name']} and {agents[1]['name']}")
        await ws.send_json({"type": "live"})
        due = time.monotonic() - LEAD_SECONDS
        frame, busy = 0, 0.0
        while not closed:
            if not any(duet.running):
                changed.clear()
                await changed.wait()
                due = time.monotonic() - LEAD_SECONDS
                continue
            started = time.monotonic()
            result = duet.step()
            busy += time.monotonic() - started
            frame += 1
            if result is not None and not closed:
                pcm, texts = result
                await ws.send_bytes(pcm)
                for agent, text in enumerate(texts):
                    if text:
                        await ws.send_json(
                            {"type": "text", "agent": agent, "text": text, "frame": frame})
            if frame % 25 == 0:
                # Above 1, the GPU is too slow to keep up with real time.
                await ws.send_json(
                    {"type": "speed", "load": round(busy / 25 / FRAME_SECONDS, 2)})
                busy = 0.0
            due += FRAME_SECONDS
            now = time.monotonic()
            due = max(due, now - LEAD_SECONDS)  # don't sprint to make up for a long stall
            await asyncio.sleep(max(0.0, due - now))
    finally:
        state.lm_gen.temp_text = solo_temperature
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


def add_routes(app: web.Application, state) -> None:
    page = Path(__file__).with_name("duet.html")

    async def handle_page(_):
        return web.FileResponse(page, headers={"Cache-Control": "no-cache"})

    async def handle_voices(_):
        return web.json_response(list_voices(state.voice_prompt_dir))

    async def handle_socket(request):
        return await handle_duet(state, request)

    app.router.add_get("/duet", handle_page)
    app.router.add_get("/api/voices", handle_voices)
    app.router.add_get("/api/duet", handle_socket)

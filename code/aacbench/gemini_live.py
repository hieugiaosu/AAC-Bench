"""Gemini Live API backend (audio in, audio out): the decision is read from a function call.

One Live session per request (no state carried between requests):
  setup        system instruction = the benchmark's system prompt + this request's text (condition, fields);
               tools = the benchmark's function (respond / answer) with the same JSON schema; audio output
               (the only modality these models have) with its transcription kept as the raw fallback;
               automatic voice activity detection off, so the turn is exactly the recording
  turn         with audio: activity start, the recording as 16 kHz PCM16 (0.5 s chunks), activity end;
               without audio: the request's text as a client-content turn (yaml text_turn: realtime to send
               it as realtime input instead)
  answer       the first function call's arguments = the parsed answer; if the model only speaks, its
               transcription is parsed as "field: value" lines (and the request is marked no_tool_call)
Live has no tool_config, so the prompt itself asks for the call (LIVE_CALL_RULE).

API keys: api_keys.txt beside run_model.sh, one key per line (# comments). Every request takes a random key;
a key that hits a rate limit rests for a while and the request moves on to another key. Keys are never logged
(only their index).
"""
import asyncio
import json
import random
import sys
import time
import wave
from pathlib import Path

from aacbench import prompts

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / ".pydeps_api"))          # google-genai, installed by setup_api.sh

LIVE_CALL_RULE = """

How to answer: you do not speak to the user in this session. When the input is complete, answer ONLY by
calling the function `{name}` exactly once, with every argument filled in. Do not say anything aloud."""

RATE_WORDS = ("429", "resource_exhausted", "resource exhausted", "quota", "rate limit", "rate_limit")
DEAD_WORDS = ("denied access", "api key not valid", "api_key_invalid", "permission_denied", "permission denied",
              "api key expired")


class KeyPool:
    """Random key per request, at most `per_key` open sessions on one key; a rate-limited key rests, a key the
    API refuses for good (project denied, invalid key) is dropped for the rest of the run."""

    def __init__(self, path: Path, rest_s: float = 60.0, per_key: int = 2):
        if not path.exists():
            raise SystemExit(f"no {path} - create it with one API key per line (see api_keys.txt.sample)")
        self.keys = [k.strip() for k in path.read_text().splitlines() if k.strip() and not k.strip().startswith("#")]
        if not self.keys:
            raise SystemExit(f"{path} holds no key")
        self.rest_s, self.per_key = rest_s, per_key
        self.resting = {}                     # index -> time it may be used again
        self.dead = set()
        self.busy = [0] * len(self.keys)

    def alive(self) -> list:
        return [i for i in range(len(self.keys)) if i not in self.dead]

    async def acquire(self) -> int:
        while True:
            now = time.time()
            ready = [i for i in self.alive() if self.resting.get(i, 0) <= now and self.busy[i] < self.per_key]
            if ready:
                i = random.choice(ready)
                self.busy[i] += 1
                return i
            if not self.alive():
                raise RuntimeError("no usable key left")
            await asyncio.sleep(0.5)

    def release(self, i: int) -> None:
        self.busy[i] -= 1

    def rest(self, i: int) -> None:
        self.resting[i] = time.time() + self.rest_s

    def drop(self, i: int) -> None:
        if i not in self.dead:
            self.dead.add(i)
            print(f"  key {i} refused by the API for good - dropped ({len(self.alive())} keys left)", flush=True)


_clients = {}


def client(key: str):
    from google import genai
    if key not in _clients:
        _clients[key] = genai.Client(api_key=key)
    return _clients[key]


def pcm16(path: str) -> bytes:
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: needs 16 kHz mono PCM16, got {w.getframerate()} Hz, {w.getnchannels()} channels")
        return w.readframes(w.getnframes())


def request_parts(task: dict, item: dict, probes: dict, style: str, policy_set: str = "all") -> tuple:
    """(system instruction, turn text or None, audio path or None, schema, tool, extra fields for the result)"""
    if task["task"] == "policy":
        cond = prompts.CONDITIONS[task["condition"]]
        schema, tool = prompts.policy_schema(style, policy_set), prompts.POLICY_TOOL
        system = prompts.policy_system(style, policy_set)
        text = prompts.policy_text(item, task["condition"], policy_set)
        audio = item["audio"][cond["audio"]] if cond["audio"] else None
        extra = {}
    else:
        trial = next(t for t in probes[item["sample_id"]]["trials"] if t["trial"] == task["trial"])
        trial = {**trial, "options": [prompts.STEM_PHRASES.get(i, {}).get(task["stem"]) or o
                                      for i, o in zip(trial.get("option_ids") or [None] * len(trial["options"]),
                                                      trial["options"])]}
        from aacbench.runner import rotate
        opts, key_at = rotate(trial, task["rotation"])
        schema, tool = prompts.perception_schema(), prompts.PERCEPTION_TOOL
        system, text, audio = prompts.PERCEPTION_SYSTEM, prompts.perception_text(opts), item["audio"][task["stem"]]
        extra = {"options": opts, "correct": prompts.LETTERS[key_at] if key_at is not None else "E",
                 "kind": trial["kind"], "key": trial["key"]}
    text = text + "\n\n" + prompts.schema_in_words(schema, "tool")
    rule = LIVE_CALL_RULE.format(name=tool["name"])
    if audio:                      # the turn is the recording alone; its written part joins the instructions
        return system + "\n\n" + text + rule, None, audio, schema, tool, extra
    return system + rule, text, None, schema, tool, extra


def live_config(cfg: dict, system: str, schema: dict, tool: dict):
    from google.genai import types
    params = {k: v for k, v in schema.items() if k != "additionalProperties"}
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=system,
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(
            name=tool["name"], description=tool["description"], parameters_json_schema=params)])],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)),
        temperature=cfg.get("temperature", 0.0),
        **({"seed": 0} if cfg.get("seed", True) else {}),
    )


async def one_session(key: str, cfg: dict, system: str, text, audio, schema: dict, tool: dict, timeout: float):
    """(function call arguments or None, transcription of anything spoken)"""
    from google.genai import types
    spoken, args = [], None
    async with client(key).aio.live.connect(model=cfg["api_model"], config=live_config(cfg, system, schema, tool)) as s:
        if audio:
            data = pcm16(audio)
            await s.send_realtime_input(activity_start=types.ActivityStart())
            step = 16000 * 2 // 2                  # 0.5 s chunks
            for i in range(0, len(data), step):
                await s.send_realtime_input(audio=types.Blob(data=data[i:i + step], mime_type="audio/pcm;rate=16000"))
            await s.send_realtime_input(activity_end=types.ActivityEnd())
        elif cfg.get("text_turn", "client_content") == "realtime":
            await s.send_realtime_input(text=text)
        else:
            await s.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=text)]),
                                        turn_complete=True)

        async def listen():
            nonlocal args
            async for msg in s.receive():
                if msg.tool_call and msg.tool_call.function_calls:
                    fc = next((f for f in msg.tool_call.function_calls if f.name == tool["name"]),
                              msg.tool_call.function_calls[0])
                    args = dict(fc.args or {})
                    return
                sc = msg.server_content
                if sc and sc.output_transcription and sc.output_transcription.text:
                    spoken.append(sc.output_transcription.text)
                if sc and sc.turn_complete:
                    return
        await asyncio.wait_for(listen(), timeout)
    return args, "".join(spoken).strip()


async def ask(task: dict, item: dict, probes: dict, cfg: dict, style: str, pool: KeyPool, timeout: float = 120,
              policy_set: str = "all"):
    """(parsed, raw, error, extra) - the same shape the vLLM path produces."""
    from aacbench.runner import normalise, parse_lines
    system, text, audio, schema, tool, extra = request_parts(task, item, probes, style, policy_set)
    err = None
    for attempt in range(cfg.get("retries", 4)):
        try:
            k = await pool.acquire()
        except RuntimeError as e:
            return None, None, str(e), extra
        try:
            args, spoken = await one_session(pool.keys[k], cfg, system, text, audio, schema, tool, timeout)
            extra = {**extra, "key_index": k}
            if args is not None:
                return normalise(args), json.dumps(args, ensure_ascii=False), None, extra
            parsed = parse_lines(spoken) if spoken else {}
            return (normalise(parsed) if parsed else None), spoken, "no_tool_call", extra
        except asyncio.TimeoutError:
            err = f"timeout after {timeout}s (key {k})"
        except Exception as e:  # noqa: BLE001 - network, API and quota errors all end up here
            err = f"{type(e).__name__}: {str(e)[:300]} (key {k})".replace(pool.keys[k], "***")
            low = str(e).lower()
            if any(w in low for w in DEAD_WORDS):
                pool.drop(k)
            elif any(w in low for w in RATE_WORDS):
                pool.rest(k)
        finally:
            pool.release(k)
        await asyncio.sleep(2 + attempt * 3 + random.random())
    return None, None, err, extra

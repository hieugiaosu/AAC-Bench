"""Send every benchmark request of a run to an OpenAI-compatible server (vLLM) and store the answers.

    python -m aacbench.runner --model qwen2-audio-7b --metadata .../metadata.jsonl --base-url http://127.0.0.1:8811/v1

Two tasks:
  policy      one request per sample x condition (aacbench.prompts.CONDITIONS)
  perception  one request per sample x stem (mixture, noise) x trial x rotation (key trials: the key sound at
              A, B, C and D in turn; the catch trial: once)
Answers go to results/<model>/<run>/raw.jsonl as they arrive, so a run that stops can be continued: requests
already answered are skipped. Everything is async with a bounded number of requests in flight; the server
batches them (and splits them over its GPUs).
"""
import argparse
import asyncio
import collections
import base64
import datetime
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import aiohttp
import yaml

from aacbench import data, prompts

HERE = Path(__file__).resolve().parent.parent


def model_config(name: str) -> dict:
    path = HERE / "models" / f"{name}.yaml"
    if not path.exists():
        sys.exit(f"no models/{name}.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.setdefault("prompt", {})
    return cfg


class Audio:
    """wav file -> data URI, read once."""
    def __init__(self):
        self.cache = {}

    def uri(self, path: str) -> str:
        if path not in self.cache:
            self.cache[path] = "data:audio/wav;base64," + base64.b64encode(Path(path).read_bytes()).decode()
        return self.cache[path]


def messages(cfg: dict, system: str, text: str, audio_uri, fields_hint: str = None) -> list:
    """Chat messages in the shape this model takes best: system role or not, audio before or after the text."""
    p = cfg["prompt"]
    if fields_hint:
        text = f"{text}\n\n{fields_hint}"
    content = [{"type": "text", "text": text}]
    if audio_uri:
        if p.get("audio_part") == "input_audio":          # OpenAI style: base64 + format (Mistral tokenizer)
            part = {"type": "input_audio", "input_audio": {"data": audio_uri.split(",", 1)[1], "format": "wav"}}
        else:
            part = {"type": "audio_url", "audio_url": {"url": audio_uri}}
        content = [part] + content if p.get("audio_first", True) else content + [part]
    if p.get("system_role", True):
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]
    for part in content:                     # no system role: the instructions open the user turn
        if part["type"] == "text":
            part["text"] = f"{system}\n\n{part['text']}"
    return [{"role": "user", "content": content}]


def request_body(cfg: dict, msgs: list, schema: dict, tool: dict, max_tokens: int) -> dict:
    body = {"model": cfg["served_name"], "messages": msgs, "temperature": 0.0, "max_tokens": max_tokens,
            "seed": 0, **(cfg.get("extra_body") or {})}
    # think: false for a reasoning model whose chat template always opens <think> (no switch to turn it off): the
    # reply starts with an empty thinking block (no_think_prefill), and the server continues right after it
    if cfg.get("think") is False and cfg.get("no_think_prefill"):
        body["messages"] = msgs + [{"role": "assistant", "content": cfg["no_think_prefill"]}]
        body.update(continue_final_message=True, add_generation_prompt=False)
    # unconstrained: the format is only asked for in the prompt. enforce_schema: false keeps the json / tool prompt
    # but sends no schema, for a tokenizer the server cannot build a grammar for (Kimi-Audio's tiktoken one)
    if cfg.get("output") == "text" or cfg.get("enforce_schema") is False:
        return body
    if cfg.get("output") == "tool":
        body["tools"] = [{"type": "function", "function": {**tool, "parameters": schema}}]
        body["tool_choice"] = {"type": "function", "function": {"name": tool["name"]}}
    else:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": tool["name"], "schema": schema,
                                                                          "strict": True}}
    return body


FIELD_LINE = re.compile(r"^\s*[-*]?\s*\**\"?([a-z_0-9]+)\"?\**\s*[:=]\s*(.*)$", re.I)


# Field names a model writes instead of the policy's own (MiMo: "discretion: Discreet"); used only when the policy's
# own field is missing
FIELD_ALIASES = {"disclosure": ("discretion", "discreet", "discrete", "privacy")}


def normalise(parsed: dict) -> dict:
    """Level names as the benchmark spells them ("notify" -> "Notify"); letters upper-case."""
    out = dict(parsed)
    for p, names in FIELD_ALIASES.items():
        if out.get(p) in (None, ""):
            out[p] = next((out[n] for n in names if out.get(n) not in (None, "")), out.get(p))
    for p, levels in data.LEVELS.items():
        v = out.get(p)
        if isinstance(v, str):
            v = v.strip().strip("\"'*.`").strip()
            out[p] = next((lv for lv in levels if lv.lower() == v.lower()), v)
    if isinstance(out.get("answer"), str):
        m = re.match(r"\s*\(?([A-Ea-e])\b", out["answer"])
        out["answer"] = m.group(1).upper() if m else out["answer"]
    return out


def parse_lines(text: str) -> dict:
    """ "field: value" lines; a value runs on until the next known field (a multi-line reply stays whole)."""
    known = set(prompts.policy_schema("observe")["properties"]) | {"answer"}
    known |= {n for names in FIELD_ALIASES.values() for n in names}
    # chat-format tokens a model may wrap the field names in (Kimi-Audio: "<|start_header_id|>initiative:<|end_header_id|>"
    # with the value on the next line) and <br> tags: line breaks, so "field:" and its value read as usual
    text = re.sub(r"<\|[^|<>]{1,40}\|>|<br\s*/?>", "\n", text)
    out, cur = {}, None
    for line in text.splitlines():
        m = FIELD_LINE.match(line)
        if m and m.group(1).lower() in known:
            cur = m.group(1).lower()
            out[cur] = m.group(2).strip()
        elif cur:
            out[cur] = (out[cur] + "\n" + line).strip()
    return out


async def read_stream(r) -> dict:
    """An OpenAI server-sent-event stream -> the shape of a non-streamed response. Reasoning a server returns apart
    (delta.reasoning_content / reasoning) is kept, closed by </think>, so think_end works either way."""
    content, reasoning = [], []
    async for raw in r.content:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = (json.loads(data).get("choices") or [{}])[0].get("delta") or {}
        except json.JSONDecodeError:
            continue
        reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
        content.append(delta.get("content") or "")
    think = "".join(reasoning)
    text = (think + "\n</think>\n" if think else "") + "".join(content)
    return {"choices": [{"message": {"content": text}}]}


def parse_answer(resp: dict, cfg: dict):
    """(parsed dict or None, raw text). JSON first (json / tool output, or a text answer that is JSON anyway),
    then "field: value" lines."""
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    raw = None
    if msg.get("tool_calls"):
        raw = msg["tool_calls"][0]["function"]["arguments"]
    if raw is None:
        raw = msg.get("content") or ""
    body = raw
    if cfg.get("think_end") and cfg["think_end"] in body:   # a reasoning model: the answer follows its thinking
        body = body.rsplit(cfg["think_end"], 1)[1]
    if cfg.get("eos_text"):                 # the model writes its end marker as text ("E[EOS]answer: E", "[EOS]{...}"):
        body = next((part for part in raw.split(cfg["eos_text"]) if part.strip()), "")   # first part with an answer
    text = body.strip()
    try:
        if text.startswith("```"):
            text = text.strip("`").split("\n", 1)[1] if "\n" in text else text
        start, end = text.index("{"), text.rindex("}") + 1
        return normalise(json.loads(text[start:end])), raw
    except (ValueError, json.JSONDecodeError):
        pass
    lines = parse_lines(body)
    if "answer" not in lines and re.fullmatch(r"\s*\(?[A-Ea-e]\)?[.)]?\s*", body or ""):
        lines = {"answer": body}
    return (normalise(lines) if lines else None), raw


def build_tasks(items: list, probes: dict, conditions: list, tasks: set, cfg: dict) -> list:
    out = []
    for it in items:
        if "policy" in tasks:
            for c in conditions:
                out.append({"id": f"policy|{it['sample_id']}|{c}", "task": "policy", "sample_id": it["sample_id"],
                            "condition": c})
        if "perception" in tasks and it["sample_id"] in probes:
            for stem in ("mixture", "noise"):
                for tr in probes[it["sample_id"]]["trials"]:
                    rotations = range(4) if tr["kind"] == "key" else [0]
                    for r in rotations:
                        out.append({"id": f"perception|{it['sample_id']}|{stem}|{tr['trial']}|r{r}", "task": "perception",
                                    "sample_id": it["sample_id"], "stem": stem, "trial": tr["trial"], "rotation": r})
    return out


def rotate(trial: dict, r: int) -> tuple:
    """(options, index of the key or None). Key trials: distractors in their order, the key inserted at r."""
    opts = list(trial["options"])
    if trial["kind"] != "key":
        return opts, None
    key = opts.pop()          # stored last
    opts.insert(r, key)
    return opts, r


def payload(task: dict, item: dict, probes: dict, cfg: dict, audio: Audio, style: str = "observe",
            policy_set: str = "all") -> tuple:
    """(request body, fields for the result line)"""
    output = cfg.get("output", "json")
    words = True             # the fields are always spelled out: some chat templates drop the tool definition
    if task["task"] == "policy":
        cond = prompts.CONDITIONS[task["condition"]]
        schema = prompts.policy_schema(style, policy_set)
        uri = audio.uri(item["audio"][cond["audio"]]) if cond["audio"] else None
        msgs = messages(cfg, prompts.policy_system(style, policy_set), prompts.policy_text(item, task["condition"], policy_set), uri,
                        prompts.schema_in_words(schema, output) if words else None)
        max_tokens = cfg.get("max_tokens_policy", 800)
        return request_body(cfg, msgs, schema, prompts.POLICY_TOOL, max_tokens), {}
    trial = next(t for t in probes[item["sample_id"]]["trials"] if t["trial"] == task["trial"])
    trial = {**trial, "options": [prompts.STEM_PHRASES.get(i, {}).get(task["stem"]) or o
                                  for i, o in zip(trial.get("option_ids") or [None] * len(trial["options"]), trial["options"])]}
    opts, key_at = rotate(trial, task["rotation"])
    schema = prompts.perception_schema()
    msgs = messages(cfg, prompts.PERCEPTION_SYSTEM, prompts.perception_text(opts), audio.uri(item["audio"][task["stem"]]),
                    prompts.schema_in_words(schema, output) if words else None)
    correct = prompts.LETTERS[key_at] if key_at is not None else "E"
    return (request_body(cfg, msgs, schema, prompts.PERCEPTION_TOOL, cfg.get("max_tokens_perception", 40)),
            {"options": opts, "correct": correct, "kind": trial["kind"], "key": trial["key"]})


async def run(args) -> None:
    cfg = model_config(args.model)
    cfg.setdefault("served_name", args.model)
    cfg["output"] = args.output or cfg.get("output", "json")
    items = data.load(args.metadata)
    if args.split:
        items = [i for i in items if i["split"] == args.split]
    if args.only:
        items = [i for i in items if i["sample_id"].startswith(tuple(args.only))]
    if args.limit:
        rng = random.Random(0)
        items = sorted(rng.sample(items, min(args.limit, len(items))), key=lambda i: i["sample_id"])
    probes = {}
    if Path(args.probes).exists():
        probes = {p["sample_id"]: p for p in map(json.loads, Path(args.probes).read_text().splitlines()) if p}
    elif "perception" in args.tasks:
        print(f"no {args.probes} - skipping the listening task")
    by_id = {i["sample_id"]: i for i in items}
    tasks = build_tasks(items, probes, args.conditions, set(args.tasks), cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    done, seen = set(), set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                seen.add(r["id"])
                if r.get("parsed") is not None:      # failed ones are asked again
                    done.add(r["id"])
            except json.JSONDecodeError:
                pass
    todo = [t for t in tasks if t["id"] not in done]
    if args.retry_failed:                           # only what was asked and failed, not what was never asked
        todo = [t for t in todo if t["id"] in seen]
    probes_sha = hashlib.sha1(Path(args.probes).read_bytes()).hexdigest()[:12] if probes else None
    old = json.loads((out_dir / "run.json").read_text()) if (out_dir / "run.json").exists() else {}
    now_sha = current_prompt_sha(args.policy_set)
    if done and (old.get("prompt_sha") not in (None, now_sha) or old.get("output", cfg["output"]) != cfg["output"]
                 or old.get("prompt_style", args.prompt_style) != args.prompt_style
                 or old.get("policy_set", "all") != args.policy_set):
        sys.exit(f"{out_dir} was run with another prompt / output / style / policy-set ({old.get('prompt_sha')}, "
                 f"{old.get('output')}, {old.get('prompt_style')}, {old.get('policy_set', 'all')}) - use a new --out folder")
    if done and old.get("probes_sha") and probes_sha and old["probes_sha"] != probes_sha:
        sys.exit(f"{args.probes} differs from the questions this run started with ({old['probes_sha']} -> {probes_sha}); "
                 f"use the old file or a new --out folder")
    meta = {"model": args.model, "config": cfg, "metadata": str(Path(args.metadata).resolve()),
            "probes": str(Path(args.probes).resolve()), "split": args.split, "limit": args.limit, "only": args.only,
            "conditions": args.conditions, "tasks": args.tasks, "samples": len(items), "prompt_style": args.prompt_style,
            "requests": len(tasks), "probes_sha": probes_sha, "policy_set": args.policy_set,
            "policies": list(prompts.POLICY_SETS[args.policy_set]),
            "output": cfg["output"], "prompt_version": prompts.PROMPT_VERSION,
            "prompt_sha": now_sha,
            "started": meta_time()}
    if args.retry_failed and old:                   # a retry keeps the run's own start time, and says when it ran
        meta["started"] = old.get("started", meta["started"])
        meta["retried"] = old.get("retried", []) + [meta_time()]
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    # progress per audio: an audio is finished when every request about it has an answer (or gave up)
    left = collections.Counter(t["sample_id"] for t in todo)
    n_audio = len({t["sample_id"] for t in tasks})
    print(f"{n_audio} audio, {len(tasks)} requests ({len(done)} already answered, {len(todo)} to go) -> {raw_path}", flush=True)

    api = cfg.get("backend") == "gemini_live"
    headers, remote = {}, cfg.get("backend") == "openai_api"
    if remote:                                    # an OpenAI-compatible endpoint elsewhere (e.g. on Modal), with a key
        args.base_url = cfg["base_url"].rstrip("/")
        key = os.environ.get(cfg.get("api_key_env", ""), "").strip()
        if not key:
            sys.exit(f"no API key: export {cfg.get('api_key_env')}=...")
        headers = {"Authorization": f"Bearer {key}"}
        print(f"{args.model}: API {args.base_url} (model {cfg.get('served_name')})", flush=True)
    if api:
        from aacbench import gemini_live
        pool = gemini_live.KeyPool(HERE / "api_keys.txt", cfg.get("key_rest_s", 60), cfg.get("sessions_per_key", 2))
        args.concurrency = min(args.concurrency, pool.per_key * len(pool.keys), cfg.get("max_concurrency") or 10 ** 6)
        print(f"Gemini Live {cfg['api_model']}: {len(pool.keys)} key x {pool.per_key} sessions/key -> "
              f"{args.concurrency} sessions at once", flush=True)
    elif not args.base_url:
        sys.exit("--base-url is needed (the model's OpenAI-compatible server)")
    elif cfg.get("max_concurrency"):              # a heavy model: fewer requests in flight than CONCURRENCY
        args.concurrency = min(args.concurrency, cfg["max_concurrency"])
        print(f"{args.model}: at most {args.concurrency} requests at once (max_concurrency)", flush=True)
    audio, sem, lock = Audio(), asyncio.Semaphore(args.concurrency), asyncio.Lock()
    # min_interval_s: requests leave at most one per this many seconds (a slow / rate-limited endpoint)
    gap, pace_lock, pace_at = float(cfg.get("min_interval_s") or 0), asyncio.Lock(), [0.0]
    if gap:
        print(f"{args.model}: at most 1 request every {gap:g} s (min_interval_s)", flush=True)

    async def pace():
        if gap:
            async with pace_lock:
                wait = pace_at[0] - time.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                pace_at[0] = time.time() + gap
    stats = {"ok": 0, "bad": 0, "t0": time.time(), "audio": n_audio - len(left), "shown": 0.0}
    timeout = aiohttp.ClientTimeout(total=cfg.get("timeout_s") if remote and cfg.get("timeout_s") else args.timeout)
    # trust_env: a remote endpoint goes out through the proxy bench.sh exports; a local server does not
    async with aiohttp.ClientSession(timeout=timeout, headers=headers, trust_env=remote) as session:
        with open(raw_path, "a", encoding="utf-8") as sink:
            async def one(task):
                async with sem:
                    parsed, raw, err, t = None, None, None, time.time()
                    if api:
                        parsed, raw, err, extra = await gemini_live.ask(task, by_id[task["sample_id"]], probes, cfg,
                                                                         args.prompt_style, pool, cfg.get("timeout_s", 120),
                                                                         args.policy_set)
                    else:
                        body, extra = payload(task, by_id[task["sample_id"]], probes, cfg, audio, args.prompt_style, args.policy_set)
                    for attempt in range(0 if api else int(cfg.get("retries", 3))):
                        try:
                            await pace()
                            t = time.time()
                            # stream: the reply comes token by token, so a proxy / gateway that cuts a connection
                            # silent for ~60 s (a long thinking phase) keeps it open
                            send = {**body, "stream": True} if cfg.get("stream") else body
                            async with session.post(f"{args.base_url}/chat/completions", json=send) as r:
                                if cfg.get("stream") and r.status == 200:
                                    resp = await read_stream(r)
                                else:
                                    resp = await r.json(content_type=None)
                            if r.status != 200:
                                err = f"{r.status}: {str(resp)[:300]}"
                                if remote and (r.status == 429 or r.status >= 500):   # busy / cold start: wait, then retry
                                    await asyncio.sleep(float(cfg.get("backoff_s", 10)) * (1 + 2 * attempt))
                                continue
                            parsed, raw = parse_answer(resp, cfg)
                            err = None if parsed is not None else "unparsable"
                            break
                        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                            err = f"{type(e).__name__}: {e}"
                            await asyncio.sleep(2 + attempt * 3)
                    line = {**task, **extra, "parsed": parsed, "raw": raw, "error": err, "final": True,
                            "latency_s": round(time.time() - t, 2)}
                    async with lock:
                        sink.write(json.dumps(line, ensure_ascii=False) + "\n")
                        sink.flush()
                        stats["ok" if parsed is not None else "bad"] += 1
                        n = stats["ok"] + stats["bad"]
                        left[task["sample_id"]] -= 1
                        stats["audio"] += left[task["sample_id"]] == 0
                        now = time.time()
                        if now - stats["shown"] >= 15 or n == len(todo):
                            stats["shown"] = now
                            rate = n / max(now - stats["t0"], 1e-6)
                            eta = (len(todo) - n) / rate / 60 if rate else 0
                            print(f"  [{time.strftime('%H:%M:%S')}] audio {stats['audio']}/{n_audio}"
                                  f"  | request {n}/{len(todo)} (ok {stats['ok']}, failed {stats['bad']})"
                                  f"  | {rate:.1f} req/s, ~{eta:.0f} min left", flush=True)
                        if err and stats["bad"] <= 5:
                            print("  error:", err[:300], flush=True)
            await asyncio.gather(*(one(t) for t in todo))
    meta["finished"] = meta_time()
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"done: {stats['ok']} answered, {stats['bad']} failed")


def current_prompt_sha(policy_set: str = "all") -> str:
    """Hash of the prompts, so a continued run is known to use the same ones."""
    system = prompts.policy_system("observe", policy_set)
    return hashlib.sha1((system + prompts.PERCEPTION_SYSTEM + json.dumps(prompts.STEM_PHRASES)).encode()).hexdigest()[:12]


def meta_time() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name of models/<name>.yaml")
    ap.add_argument("--metadata", default=str(HERE.parent / "data/metadata.jsonl"))
    ap.add_argument("--base-url", help="vLLM server (not needed for API backends)")
    ap.add_argument("--probes", default=str(HERE.parent / "data/probes.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["policy", "perception"])
    ap.add_argument("--conditions", nargs="+", default=list(prompts.CONDITIONS))
    ap.add_argument("--split", help="dev | test")
    ap.add_argument("--only", nargs="*", help="sample id prefixes")
    ap.add_argument("--limit", type=int, help="random subset of this many samples (seeded)")
    ap.add_argument("--retry-failed", action="store_true", help="ask again only the requests that failed")
    ap.add_argument("--prompt-style", default="observe", choices=prompts.PROMPT_STYLES,
                    help="observe (the model writes what matters in the input, then decides)")
    ap.add_argument("--policy-set", default="all", choices=list(prompts.POLICY_SETS),
                    help="all (the five policies)")
    ap.add_argument("--output", choices=("json", "tool", "text"),
                    help="output format; default: the model's yaml (json if unset)")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=600)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

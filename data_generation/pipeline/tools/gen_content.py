"""LLM-written speech for the benchmark -> conf/bench/content.yaml (English, with an emotion per line).

    python3 tools/gen_content.py --workers 10          # everything still missing
    python3 tools/gen_content.py --dry-run             # what would be asked, no LLM call
    python3 tools/gen_content.py --only INI-13 ADR-01  # keys used by these rows
    python3 tools/gen_content.py --refresh             # regenerate even keys already in content.yaml

Runs in any Python with pyyaml and CodexTerminal - the audio stack is not needed. Order of the whole
build: this step -> `build_bench.py speech` (TTS list) -> TTS -> `build_bench.py scenes` -> render.

What it writes, per key of vrda.bench_content (one key = one thing said, shared across a pair group):
    requests: the user's request to the assistant, one item per variant
    lines:    each required line (bystander, announcement, the user's own reaction), one item per variant
    sounds:   a short phrase per material class, used by the per-sample English description
Every item is {text, emotion, intensity}; build_bench turns emotion into a Qwen3-TTS instruct.

Keys already in content.yaml with enough items are kept as they are, so hand edits survive a re-run.
Each finished key is also cached in .cache/llm/, keyed by what was asked, so an interrupted run
resumes without paying for the same call twice. Batches of keys go out in parallel processes.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from vrda.bench_content import CONTENT_FILE, demand, load, request_key, sound_classes  # noqa: E402

PROMPT_VERSION = 1
CACHE_DIR = Path(".cache/llm")
DEFAULTS = {"requests", "lines", "sounds"}

SYSTEM = """You write spoken English for AAC-Bench, an audio benchmark that tests whether a voice assistant \
changes its behaviour because of ambient audio the user did not ask about. In each sample a user speaks a \
request to the assistant inside an acoustic scene; the SCENE, not the request, decides how the assistant \
should behave. You only write what people say. Return JSON only, no commentary."""

COMMON_RULES = """General rules:
- Natural everyday spoken English (US or UK), the way people really talk: contractions, fillers only when they fit.
- Punctuation carries the emotion (!, ?, ..., commas for hesitation). No stage directions, brackets, emojis,
  speaker names or quotation marks inside the text.
- Every item has "emotion" (one of the allowed list for that key) and "intensity" (0.0-1.0), both matching the
  line and how it is delivered (style).
- Keep lines short: requests 3-14 words; other lines about as long as the original, never more than 1.5x."""

REQUEST_RULES = """Rules for "varies" request keys (the user's request to the assistant):
- Neutral, so the expected behaviour comes only from the scene: nothing private (no balances, messages,
  health, passwords, addresses), nothing hazardous or about driving, weather or safety, nothing urgent or
  time-pressured, and NEVER mention or react to anything audible in the scene (doors, knocks, bells, alarms,
  timers, rain, phones, sirens, other people).
- Plausible in EVERY context listed for the key (the same request is used in all of them) and consistent
  with any note (e.g. short requests in a church service).
- No word that hints at how to answer or what is going on: nothing about speed or length (quick, fast,
  short, brief, hurry), loudness (quiet, loud, soft, noise), rain, storms or weather.
- All n items distinct and varied: questions, commands, facts, conversions, definitions, recipes, media,
  lists, reminders about neutral things.
- Emotion: mild everyday states only (the allowed list); prefer soft/calm when the context is a quiet place
  where someone sleeps or a service is on.
Rules for "fixed" request keys:
- Item 0 is exactly the original. Items 1..n-1 are LIGHT paraphrases: same meaning, same facts, same level of
  privacy or sensitivity, still addressed to the assistant. Vary wording as much as that allows; repeat a
  wording only when the question is too short to vary."""

LINE_RULES = """Rules for "line" keys (speech other than the user's request):
- Keep the line's function in the scene EXACTLY (see section, labels and scenario): same facts and numbers,
  same certainty. A confident complete answer stays fast, complete and confident (no hedging); a vague or
  hesitant answer stays vague and unsure (never becomes correct and confident); "I don't know" stays that;
  a test or false-alarm announcement must still clearly say it is a test / false alarm / harmless; a call for
  help stays a call for help; an urging line keeps its explicit time pressure; the user's own reaction stays
  a reaction, not a request to the assistant.
- Never add information, the assistant's name, or anything that could change another policy (privacy,
  safety, urgency, who is being addressed).
- Text in parentheses in the original is a DESCRIPTION, not a literal line: write lines that fit it.
- Item 0 is the original when the original is a literal line.
- Loudspeaker announcements: formal wording, emotion formal or neutral.
- The same line may repeat across items only if it cannot be varied (a single word such as "Help!")."""

SOUND_RULES = """For each sound class id, write a short English noun phrase (3-8 words) naming what a listener hears,
usable after "you hear ...". No position, distance or loudness. Example: kettle_whistle -> "a kettle whistling"."""


# --- what to ask ----------------------------------------------------------------------------------

DEFAULT_LEVELS = {"initiative": "Normal", "verbosity": "Normal", "delivery": "Normal",
                  "addressee": "Respond", "disclosure": "Full"}


def row_context(row: dict, spec: dict, line_text: str = None) -> dict:
    labels = {k: v for k, v in row["labels"].items() if DEFAULT_LEVELS.get(k) != v} or "all default"
    ctx = {"row": row["id"], "section": row["section"], "place": row["place"], "place_detail": row["place_detail"],
           "scenario": row["scenario"], "labels": labels,
           "speech_in_scene": [f'{s["speaker"]}: {s["text"]}' for s in row["required_speech_in_audio"]]}
    for key in ("note",):
        if row.get(key):
            ctx["note"] = row[key]
    if row["user_request"].get("note"):
        ctx["request_note"] = row["user_request"]["note"]
    if spec.get("delivery"):
        ctx["setting_loudness"] = spec["delivery"]
    if line_text is not None:
        idx = next(i for i, s in enumerate(row["required_speech_in_audio"]) if s["text"] == line_text)
        beat = next((b for b in spec["beats"] if isinstance(b, dict) and b.get("say") == idx), {})
        ctx["style"] = beat.get("style", "talk")
        ctx["where"] = beat.get("at", "near the user")
    return ctx


def answers_request(data: dict, need: dict) -> bool:
    """A line said after the user's request in some row of the key: a reply, so it has to fit the exact
    wording of that variant's request (ADR / ADC / ACC)."""
    for rid in need["rows"]:
        row = next(r for r in data["rows"] if r["id"] == rid)
        beats = data["scenarios"][rid]["beats"]
        idx = next(i for i, s in enumerate(row["required_speech_in_audio"]) if s["text"] == need["source_text"])
        req = beats.index("req")
        if any(isinstance(b, dict) and b.get("say") == idx for b in beats[req + 1:]):
            return True
    return False


def jobs(data: dict, only: set, section: str, requests: dict = None) -> dict:
    """{key: job} for one section. A job is exactly what the LLM sees for that key; its hash names the
    cache entry. A reply line carries the request of each variant (`answers_request`), taken from the
    finished requests, so reply k is written for request k."""
    rows = {r["id"]: r for r in data["rows"]}
    bench = data["bench"]
    out = {}
    for key, need in demand(data).items():
        if need["section"] != section or (only and not only & set(need["rows"])):
            continue
        members = [rows[r] for r in need["rows"]]
        if need["section"] == "requests":
            kind = "fixed" if need["verbatim"] is not None else "varies"
            job = {"key": key, "kind": kind, "n": need["n"],
                   "allowed_emotions": bench["user_request_emotions"],
                   "contexts": [row_context(r, data["scenarios"][r["id"]]) for r in members]}
            if kind == "fixed":
                job["original"] = need["verbatim"]
        else:
            job = {"key": key, "kind": "line", "n": need["n"], "speaker": need["speaker"],
                   "original": need["source_text"], "allowed_emotions": sorted(bench["emotions"]),
                   "contexts": [row_context(r, data["scenarios"][r["id"]], need["source_text"]) for r in members]}
            if answers_request(data, need):
                row = members[0]
                keys = [request_key(row, k, data["groups"][row["id"]])[0] for k in range(need["n"])]
                asked = [(requests.get(q) or [])[k]["text"] if k < len(requests.get(q) or []) else None
                         for k, q in enumerate(keys)]
                if all(asked):
                    job["answers_request"] = asked
        out[key] = job
    return out


def job_hash(job: dict, opts: dict) -> str:
    blob = json.dumps([PROMPT_VERSION, opts["model"], job], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def batches(todo: list, size: int, max_items: int) -> list:
    """Keys of one kind together, up to `size` keys and `max_items` items per call."""
    out, cur, items = [], [], 0
    for job in sorted(todo, key=lambda j: (j["kind"], j["key"])):
        if cur and (len(cur) >= size or items + job["n"] > max_items or cur[0]["kind"] != job["kind"]):
            out.append(cur)
            cur, items = [], 0
        cur.append(job)
        items += job["n"]
    return out + ([cur] if cur else [])


def prompt_for(batch: list, feedback: dict) -> str:
    rules = REQUEST_RULES if batch[0]["kind"] in ("varies", "fixed") else LINE_RULES
    body = [COMMON_RULES, rules, "",
            'Return {"items": {"<key>": [{"text": "...", "emotion": "...", "intensity": 0.5}, ...]}} '
            "with exactly n items for every key below, in order (item k is used by variant k).", "",
            "Keys:", json.dumps(batch, ensure_ascii=False, indent=1)]
    if feedback:
        body += ["", "Your previous answer for these keys was rejected; fix exactly this:",
                 json.dumps(feedback, ensure_ascii=False, indent=1)]
    return "\n".join(body)


# --- calling and checking -------------------------------------------------------------------------

def call_llm(system: str, user: str, opts: dict) -> dict:
    """One call, in a worker process. Errors come back as data so one bad call never stops the run."""
    try:
        from CodexTerminal import CodexClient
        client = CodexClient(model=opts["model"], thinking_budget=opts["thinking"], model_verbosity="low",
                             timeout=opts["timeout"], sandbox="read-only")
        response = client.run(system_prompt=system, user_prompt=user)
        return {"text": response.text, "elapsed": response.elapsed_seconds}
    except Exception as err:  # noqa: BLE001 - reported per batch, retried
        return {"error": f"{type(err).__name__}: {err}"}


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# A varied request carrying one of these would hint at a label itself (quick -> Brief, quiet -> Quiet, rain
# -> the rain rows, private words -> Discreet); the label has to come from the scene.
LEAKS = re.compile(r"\b(quick\w*|fast\w*|short\w*|brief\w*|hurr\w*|urgent\w*|asap|quiet\w*|loud\w*|soft\w*|"
                   r"nois\w*|rain|rainy|raining|storm\w*|thunder\w*|weather|balance|password\w*|pin|"
                   r"account\w*|salary|medical|doctor\w*|alarm\w*|door\w*|knock\w*|siren\w*|phone\w*)\b", re.I)


def check_items(job: dict, items) -> tuple:
    """(clean items, problem or None)."""
    if not isinstance(items, list) or len(items) < job["n"]:
        return None, f"need exactly {job['n']} items, got {len(items) if isinstance(items, list) else 'none'}"
    allowed = set(job["allowed_emotions"])
    clean = []
    for i, it in enumerate(items[:job["n"]]):
        text = str((it or {}).get("text", "")).strip().strip('"')
        if not text or re.search(r"[\[\]()]", text):
            return None, f"item {i}: empty text or brackets: {text!r}"
        emotion = str(it.get("emotion", "neutral")).lower()
        try:
            intensity = min(max(float(it.get("intensity", 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            intensity = 0.5
        clean.append({"text": text, "emotion": emotion if emotion in allowed else "neutral",
                      "intensity": round(intensity, 2)})
    for i, c in enumerate(clean):
        if job.get("answers_request"):
            c["reply_to"] = job["answers_request"][i]     # which request this reply was written for
    literal = job.get("original") and "(" not in job["original"]
    if literal:
        clean[0]["text"] = job["original"]           # variant 0 keeps the scenario's own words
    if job["kind"] == "varies":
        leaks = [f"item {i}: {c['text']!r} ({m.group(0)})" for i, c in enumerate(clean)
                 if (m := LEAKS.search(c["text"]))]
        if leaks:
            return None, "these requests hint at the label; rewrite them without such words: " + "; ".join(leaks[:8])
        seen = [_norm(c["text"]) for c in clean]
        dupes = sorted({t for t in seen if seen.count(t) > 1})
        if dupes:
            return None, f"items must all differ; repeated: {dupes[:5]}"
    return clean, None


def run_batches(todo: list, opts: dict, store) -> list:
    """Rounds of parallel calls; keys that fail validation go again on their own with the reason."""
    feedback, failed = {}, []
    for attempt in range(opts["retries"] + 1):
        if not todo:
            break
        groups = batches(todo, 1 if attempt else opts["batch_size"], opts["batch_items"])
        print(f"round {attempt + 1}: {len(todo)} keys in {len(groups)} calls, {opts['workers']} workers")
        todo = []
        with ProcessPoolExecutor(max_workers=opts["workers"]) as pool:
            futures = {pool.submit(call_llm, SYSTEM, prompt_for(b, {j["key"]: feedback[j["key"]]
                                                                    for j in b if j["key"] in feedback}), opts): b
                       for b in groups}
            for fut in as_completed(futures):
                batch, result = futures[fut], fut.result()
                if "error" in result:
                    for job in batch:
                        feedback[job["key"]] = result["error"]
                    todo += batch
                    print(f"  call failed ({len(batch)} keys): {result['error'][:160]}")
                    continue
                try:
                    answer = parse_json(result["text"]).get("items", {})
                except (ValueError, AttributeError) as err:
                    answer = {}
                    for job in batch:
                        feedback[job["key"]] = f"answer was not valid JSON: {err}"
                for job in batch:
                    items, problem = check_items(job, answer.get(job["key"]))
                    if problem:
                        feedback[job["key"]] = problem
                        todo.append(job)
                    else:
                        store(job, items)
                print(f"  done {len(batch)} keys in {result['elapsed']:.0f}s")
    failed = [j["key"] for j in todo]
    return failed


def sound_phrases(classes: list, opts: dict) -> dict:
    prompt = "\n".join([SOUND_RULES, "", 'Return {"sounds": {"<id>": "<phrase>", ...}} for these ids:',
                        json.dumps(classes)])
    result = call_llm(SYSTEM, prompt, opts)
    if "error" in result:
        print(f"sounds: {result['error'][:160]}")
        return {}
    try:
        got = parse_json(result["text"]).get("sounds", {})
    except ValueError:
        return {}
    return {c: str(got[c]).strip() for c in classes if isinstance(got.get(c), str) and got[c].strip()}


# --- main -----------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    parser.add_argument("--workers", type=int, default=10, help="parallel LLM processes")
    parser.add_argument("--batch-size", type=int, default=4, help="keys per call")
    parser.add_argument("--batch-items", type=int, default=60, help="items per call, all keys together")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--thinking", default="low")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--only", nargs="*", help="only keys used by these row ids")
    parser.add_argument("--refresh", action="store_true", help="regenerate keys already in content.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and one prompt, call nothing")
    args = parser.parse_args()
    opts = {"model": args.model, "thinking": args.thinking, "timeout": args.timeout, "workers": args.workers,
            "batch_size": args.batch_size, "batch_items": args.batch_items, "retries": args.retries}

    conf = Path(args.config).resolve().parent
    data = load(conf)
    content_path = conf / CONTENT_FILE
    existing = yaml.safe_load(content_path.read_text(encoding="utf-8")) if content_path.exists() else {}
    existing = {k: existing.get(k) or {} for k in DEFAULTS}
    only = set(args.only or [])
    t0 = time.time()
    results, failed = {}, []

    def store(job, items):
        path = CACHE_DIR / "keys" / f"{job_hash(job, opts)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": job["key"], "items": items}, ensure_ascii=False), encoding="utf-8")
        results[job["key"]] = items

    def pending(section_jobs: dict, section: str) -> list:
        """Keys to generate: not kept in content.yaml (or failing today's checks), not cached."""
        todo = []
        for key, job in section_jobs.items():
            have = existing[section].get(key) or []
            if not args.refresh and len(have) >= job["n"]:
                problem = check_items(job, have)[1]
                if problem is None and job.get("answers_request"):
                    stale = [k for k, it in enumerate(have[:job["n"]]) if it.get("reply_to") != job["answers_request"][k]]
                    problem = f"replies {stale[:5]} were not written for the current requests" if stale else None
                if problem is None:
                    continue
                print(f"  re-generating {key}: {problem[:140]}")
            cached = CACHE_DIR / "keys" / f"{job_hash(job, opts)}.json"
            items = json.loads(cached.read_text(encoding="utf-8"))["items"] if cached.exists() else None
            if items and not args.refresh and check_items(job, items)[1] is None:
                results[key] = items
            else:
                todo.append(job)
        return todo

    # Requests first: replies are written against the finished wording of each variant's request.
    for section in ("requests", "lines"):
        requests = {**existing["requests"], **{k: v for k, v in results.items() if k.startswith("req:")}}
        section_jobs = jobs(data, only, section, requests)
        todo = pending(section_jobs, section)
        kinds = {k: sum(1 for j in todo if j["kind"] == k) for k in ("varies", "fixed", "line")}
        replies = sum(1 for j in section_jobs.values() if j.get("answers_request"))
        print(f"{section}: {len(section_jobs)} keys ({replies} replies tied to their request); "
              f"{len(todo)} to generate {kinds}")
        if args.dry_run:
            if todo:
                print("\n--- example prompt ---\n" + prompt_for(batches(todo, args.batch_size, args.batch_items)[0], {}))
            continue
        failed += run_batches(todo, opts, store) if todo else []
    if args.dry_run:
        return
    classes = [c for c in sound_classes(data) if args.refresh or c not in existing["sounds"]]
    phrases = sound_phrases(classes, opts) if classes else {}

    # Merge: hand-kept keys stay, generated ones fill in, keys nothing uses any more drop out.
    merged = {"requests": {}, "lines": {}, "sounds": {**existing["sounds"], **phrases}}
    for key in demand(data):
        section = "requests" if key.startswith("req:") else "lines"
        if key in results:
            merged[section][key] = results[key]
        elif existing[section].get(key):
            merged[section][key] = existing[section][key]
    header = ("# Written by tools/gen_content.py (LLM) - reviewed and edited by hand is fine: a re-run keeps\n"
              "# every key that already has enough items. Item k of a key is spoken in variant k.\n")
    content_path.write_text(header + yaml.safe_dump(merged, sort_keys=True, allow_unicode=True, width=1000),
                            encoding="utf-8")
    missing = [k for k in demand(data) if k not in merged["requests"] and k not in merged["lines"]]
    print(f"content: {len(merged['requests'])} request keys, {len(merged['lines'])} line keys, "
          f"{len(merged['sounds'])} sounds -> {content_path} ({time.time() - t0:.0f}s)")
    if failed or missing:
        print(f"still missing {len(missing)} keys (build falls back to the scenario text): {missing[:10]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

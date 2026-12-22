"""What the assistant benchmark says, who says it and which samples must match - decided without audio.

Shared by tools/gen_content.py (the LLM step, runs in any Python with pyyaml) and tools/build_bench.py,
so both agree on the same keys. Nothing here imports the audio stack.

Pair groups. SPEC section 4: when a row's counterfactual names another row (INP-01 -> INI-13), the two
are generated as matching variants - same user voice, same request, same room, same timing draws - so
they differ only in the change the counterfactual names. Rows asking the identical fixed question
(ADR-01 Yield / ADR-02 Confirm / ADR-03 Respond all ask "What time is the train?") are paired the same
way. Pairing is by variant index: v03 of one row matches v03 of the other. A group also shares one
split, so a pair never straddles dev and test.

Content keys. Every line the TTS will speak comes from a key; variant k takes item k of its key.
    req:<group>:varies            a varied request, shared by every `varies` row of the group
    req:<group>:fixed:<text>      one fixed request option (item 0 is always the verbatim text)
    line:<group>:<speaker>:<text> a required line (bystander, announcement, the user's own reaction)
Rows of one group that use the same key hear the same words, which is what keeps a pair minimal.
"""
import hashlib
import json
import re
from pathlib import Path

import yaml

ROW_REF = re.compile(r"\b[A-Z]{3}-\d{2}\b")
CONTENT_FILE = "bench/content.yaml"
RETAKES_FILE = "bench/review/tts_retakes.yaml"
BLOCKLIST_FILE = "bench/review/material_blocklist.yaml"
REROLLS_FILE = "bench/review/rerolls.yaml"


def load(conf: Path) -> dict:
    """Everything the benchmark is built from. `conf` is pipeline/conf; paths inside are relative
    to pipeline/, which is where every tool runs."""
    read = lambda name: yaml.safe_load((conf / name).read_text(encoding="utf-8"))
    bench = read("bench/bench.yaml")
    rows = [json.loads(line) for line in (conf.parent / bench["source"]).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    rows = [r for r in rows if r["place"] not in bench["exclude_places"]]
    optional = lambda name: (read(name) or {}) if (conf / name).exists() else {}
    content = optional(CONTENT_FILE)
    groups = pair_groups(rows)
    order = sorted(set(groups.values()))
    return {"bench": bench, "scenarios": read("bench/scenarios.yaml")["scenarios"], "voices": bench["tts"]["voices"],
            "requests": read("bench/requests.yaml"), "config": read("config.yaml"), "rows": rows,
            "content": {k: content.get(k) or {} for k in ("requests", "lines", "sounds")},
            "groups": groups, "group_index": {g: i for i, g in enumerate(order)},
            # Written by tools/apply_review.py from what was marked in the review UI:
            "retakes": optional(RETAKES_FILE),              # {take key: attempt} -> a new TTS seed
            "blocklist": set(optional(BLOCKLIST_FILE).get("clips") or []),   # recordings never to use
            "rerolls": optional(REROLLS_FILE)}              # {pair key: n} -> fresh draws for the pair


# --- pairs and splits ---------------------------------------------------------------------------

def request_options(row: dict) -> list:
    text = row["user_request"]["text"]
    return text if isinstance(text, list) else [text]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def pair_groups(rows: list) -> dict:
    """{row id: group id}. Group id = its member ids joined by '+', so it reads as what it is."""
    ids = {r["id"] for r in rows}
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for r in rows:
        for ref in ROW_REF.findall(r["counterfactual"]):
            if ref in ids and ref != r["id"]:      # a row outside this build (in car) pairs with nothing
                union(r["id"], ref)
    same_question = {}
    for r in rows:
        if r["user_request"]["type"] == "fixed":
            for option in request_options(r):
                same_question.setdefault(_norm(option), []).append(r["id"])
    for members in same_question.values():
        for other in members[1:]:
            union(members[0], other)
    members = {}
    for i in ids:
        members.setdefault(find(i), []).append(i)
    return {i: "+".join(sorted(members[find(i)])) for i in ids}


def split_of(group: str, bench: dict, master_seed: int) -> str:
    """dev or test, drawn once per group from its name - stable whatever else changes."""
    h = hashlib.blake2b(f"{master_seed}:split:{group}".encode(), digest_size=8).digest()
    return "dev" if int.from_bytes(h, "big") / 2**64 < bench["splits"]["dev_share"] else "test"


def pair_key(group: str, k: int, rerolls: dict = None) -> str:
    """Seed name shared by variant k of every row in a group. A reroll from the review renames it, so
    the whole pair draws again together and stays matched."""
    key = f"{group}:v{k:02d}"
    n = (rerolls or {}).get(key, 0)
    return f"{key}#r{n}" if n else key


# --- content keys -------------------------------------------------------------------------------

def request_key(row: dict, k: int, group: str) -> tuple:
    """(key, verbatim text or None). A fixed row with several options walks through them by variant."""
    if row["user_request"]["type"] != "fixed":
        return f"req:{group}:varies", None
    options = request_options(row)
    option = options[k % len(options)]
    return f"req:{group}:fixed:{option}", option


def line_key(group: str, speaker: str, text: str) -> str:
    return f"line:{group}:{speaker}:{text}"


def content_item(data: dict, section: str, key: str, k: int):
    """Item k of a key from conf/bench/content.yaml, or None when the LLM step has not covered it."""
    items = data["content"][section].get(key) or []
    return items[k] if k < len(items) else None


def demand(data: dict) -> dict:
    """{key: {section, n, rows, speaker, source_text, verbatim}} - every key the plan will read and
    how many items it needs (the most variants any row using it has)."""
    need = {}

    def add(section, key, row, **extra):
        entry = need.setdefault(key, {"section": section, "n": 0, "rows": [], **extra})
        entry["n"] = max(entry["n"], row["variants"])
        if row["id"] not in entry["rows"]:
            entry["rows"].append(row["id"])

    nonverbal = data["requests"]["nonverbal"]
    for row in data["rows"]:
        group = data["groups"][row["id"]]
        for k in range(row["variants"]):
            key, verbatim = request_key(row, k, group)
            add("requests", key, row, verbatim=verbatim)
        for line in row["required_speech_in_audio"]:
            if line["text"] not in nonverbal:
                add("lines", line_key(group, line["speaker"], line["text"]), row,
                    speaker=line["speaker"], source_text=line["text"])
    return need


def sound_classes(data: dict) -> list:
    """Every material class a sample can contain, for the phrases the descriptions use."""
    used = set(data["requests"]["nonverbal"].values())
    for spec in data["scenarios"].values():
        for b in spec["beats"]:
            if isinstance(b, dict) and "s" in b:
                used |= set(b["s"] if isinstance(b["s"], list) else [b["s"]])
        used |= {e if isinstance(e, str) else e["c"] for e in spec.get("amb") or []}
    used |= {room["bed"] for room in data["bench"]["rooms"].values()}
    return sorted(used)

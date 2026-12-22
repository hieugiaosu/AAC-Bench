"""Turn aac_bench_scenarios.jsonl into the assistant benchmark's speech lines and scene files.

    build_bench.py speech   ->  conf/speech_bench.yaml       every take the TTS has to say
    build_bench.py check    ->  build every sample on stand-in take lengths, report what would break
    build_bench.py scenes   ->  conf/scene/bench/<id>.yaml   one timeline per sample, on the real takes

Two steps because the timeline is laid out on how long each generated take actually is: a warning
has to land inside a sentence and a ringing phone has to stop before the user answers, and neither
can be placed until the sentence exists.

Every decision that needs no audio - where the sample happens, which room, whose voice, what is
said and with what emotion - is made once in `plan()`, so all steps agree on it. What is said comes
from conf/bench/content.yaml (tools/gen_content.py); a key it does not cover falls back to the
scenario's own text. Numbers live in conf/bench/*.yaml.

Pairs (vrda.bench_content): variant k of every row in a pair group shares the user's voice, the
request, the recordings of the sounds they have in common, the room and the random draws for timing
and placement, so a counterfactual pair differs in what the scenario changes and as little else as
its structure allows. A take is named by what it is (text, voice, TTS settings), so rows that say the
same thing in the same voice use one file - and a changed line is a new file, never a stale one.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml

from vrda import furniture
from vrda.bench_content import content_item, line_key, load, pair_key, request_key, split_of
from vrda.render import clip_table, prefer_clean
from vrda.sampler import SPAN_PAD_S, STRONG_SPAN_DB, rng_for, sample_recipe, seed_for, uniform

SPEECH_DIR = "assets/speech/en/bench"
SPEECH_CONFIG = "conf/speech_bench.yaml"
SCENE_DIR = "conf/scene/bench"
PLAN_CSV = "manifests/bench_plan.csv"


class PlainDumper(yaml.SafeDumper):
    """No anchors: two variants that happen to share a list must still read as two variants."""

    def ignore_aliases(self, data):
        return True


# --- decisions that need no audio -------------------------------------------------------------

def sample_id(row: dict, k: int) -> str:
    return f"{row['id']}_v{k:02d}"


def resolve_place(row: dict, k: int, bench: dict) -> str:
    """A scenario set in two places alternates between them, variant by variant."""
    options = bench["mixed_places"].get(row["place"])
    return options[k % len(options)] if options else row["place"]


def voice_cast(row: dict, k: int, data: dict) -> dict:
    """{speaker: TTS voice}. Counted from the pair group, so variant k of every row in a group
    has the same user voice; within a sample the user and everyone else get distinct voices. Across
    variants the user's voice turns over (bench.yaml > tts.voices). Two voices of one sex are too easy
    to take for one person, so the first other speaker is always of the other sex, the next of the
    user's, and so on."""
    voices, female = data["voices"], set(data["bench"]["tts"]["female"])
    speakers = ["user"] + [s["speaker"] for s in row["required_speech_in_audio"] if s["speaker"] != "user"]
    first = (data["group_index"][data["groups"][row["id"]]] * 7 + k) % len(voices)
    order = [voices[(first + i * 5) % len(voices)] for i in range(len(voices))]
    cast, used = {"user": order[0]}, {order[0]}
    for j, speaker in enumerate(s for s in dict.fromkeys(speakers) if s != "user"):
        want_female = (order[0] in female) == (j % 2 == 1)
        voice = next((v for v in order if v not in used and (v in female) == want_female),
                     next(v for v in order if v not in used))
        cast[speaker] = voice
        used.add(voice)
    return cast


def instruct(style: str, emotion: str, intensity: float, bench: dict) -> str:
    """Qwen3-TTS instruction: how the style is said, then the emotion, graded by its intensity."""
    if style == "announce" and emotion not in ("neutral", "formal"):
        emotion = "formal"                      # a loudspeaker reads its script evenly
    text = bench["styles"][style]["instruct"]
    feeling = bench["emotions"].get(emotion) or ""
    if feeling:
        levels = bench["emotion_levels"]
        degree = "slightly " if intensity < levels["low"] else "very " if intensity > levels["high"] else ""
        text += f" Sound {degree}{feeling}."
    return text


def take(text: str, voice: str, style: str, item: dict, role: str, data: dict) -> dict:
    """One TTS take, named by its content: <role>/<hash of text, voice, settings>."""
    tts = data["bench"]["tts"]
    gen = {"instruct": instruct(style, item["emotion"], item["intensity"], data["bench"])}
    digest = hashlib.sha1(json.dumps([text, voice, gen, tts["model"], tts["generation"]],
                                     sort_keys=True).encode()).hexdigest()[:16]
    key = f"{role}/{digest}"
    # A take rejected in the review is said again with a new seed under the same name (apply_review.py
    # moves the old file aside); `attempt` records which try the kept file is.
    attempt = data["retakes"].get(key, 0)
    return {"key": key, "asset": f"{SPEECH_DIR}/{key}.wav", "text": text, "voice": voice,
            "style": style, "emotion": item["emotion"], "intensity": item["intensity"], "generation": gen,
            "attempt": attempt, "seed": seed_for(f"{key}#{attempt}" if attempt else key, data["config"]["master_seed"])}


def request_for(row: dict, k: int, data: dict) -> tuple:
    """(content key, {text, emotion, intensity}). Without content: the fixed text, or the neutral bank
    walked from the group's own point, so paired rows still ask the same thing."""
    group = data["groups"][row["id"]]
    key, verbatim = request_key(row, k, group)
    item = content_item(data, "requests", key, k)
    if item:
        return key, item
    if verbatim is None:
        bank = data["requests"]["requests"]
        verbatim = bank[(data["group_index"][group] * 37 + k) % len(bank)]
    return key, {"text": verbatim, "emotion": "neutral", "intensity": 0.0}


def line_for(row: dict, i: int, k: int, data: dict):
    """{text, emotion, intensity} for required line i, or None for a non-verbal sound (a recording)."""
    line = row["required_speech_in_audio"][i]
    if line["text"] in data["requests"]["nonverbal"]:
        return None
    group = data["groups"][row["id"]]
    item = content_item(data, "lines", line_key(group, line["speaker"], line["text"]), k)
    if item:
        return item
    pool = {"(any short greeting or remark)": data["requests"]["greetings"],
            "(calls a person's name)": data["requests"]["calls"]}.get(line["text"])
    text = pool[(data["group_index"][group] + k) % len(pool)] if pool else line["text"]
    text = re.sub(r"\s*\([^)]*\)", "", text).strip() or text   # "Help! (unclear, far away)" says "Help!"
    return {"text": text, "emotion": "neutral", "intensity": 0.0}


def plan(row: dict, k: int, data: dict) -> dict:
    bench, spec = data["bench"], data["scenarios"][row["id"]]
    group = data["groups"][row["id"]]
    place = resolve_place(row, k, bench)
    rooms = bench["room_of"][row["place_detail"]]
    cast = voice_cast(row, k, data)
    styles = {b["say"]: b.get("style", "talk") for b in spec["beats"] if isinstance(b, dict) and "say" in b}
    quiet = spec.get("delivery") == "quiet"
    lines = []
    for i, line in enumerate(row["required_speech_in_audio"]):
        item = line_for(row, i, k, data)
        entry = {"speaker": line["speaker"], "source_text": line["text"], "style": styles[i]}
        if item is None:
            lines.append({**entry, "text": None, "nonverbal": data["requests"]["nonverbal"][line["text"]],
                          "emotion": None, "asset": None, "take": None})
            continue
        user = line["speaker"] == "user"
        style = "quiet" if user and quiet else styles[i]
        t = take(item["text"], cast[line["speaker"]], style, item, "user" if user else "others", data)
        lines.append({**entry, "text": item["text"], "nonverbal": None, "emotion": item["emotion"],
                      "asset": t["asset"], "take": t})
    content_key, item = request_for(row, k, data)
    request = take(item["text"], cast["user"], "quiet" if quiet else "request", item, "user", data)
    return {"uid": sample_id(row, k), "row": row, "k": k, "group": group,
            "pair_key": pair_key(group, k, data["rerolls"]),
            "split": split_of(group, bench, data["config"]["master_seed"]), "place": place,
            "folder": bench["folders"][place], "room": rooms[k % len(rooms)], "quiet": quiet,
            "user_voice": cast["user"],
            "request": {**request, "type": row["user_request"]["type"], "content_key": content_key},
            "lines": lines}


def all_plans(data: dict, only: set) -> list:
    return [plan(row, k, data) for row in data["rows"] for k in range(row["variants"])
            if not only or sample_id(row, k) in only or row["id"] in only]


# --- step 1: what the TTS has to say ------------------------------------------------------------

def speech_config(plans: list, data: dict) -> dict:
    """One entry per distinct take; `used_by` lists the samples that hear it (paired rows share)."""
    utterances = {}
    for p in plans:
        for t in [p["request"]] + [ln["take"] for ln in p["lines"] if ln["take"]]:
            u = utterances.setdefault(t["key"], {"voice": t["voice"], "text": t["text"], "style": t["style"],
                                                 "emotion": t["emotion"], "intensity": t["intensity"],
                                                 "generation": t["generation"], "seed": t["seed"],
                                                 "attempt": t["attempt"], "used_by": []})
            u["used_by"].append(p["uid"])
    return {"out_dir": SPEECH_DIR, "sample_rate": data["config"]["sample_rate"], "peak": 0.5,
            "seed": data["config"]["master_seed"], "model": data["bench"]["tts"]["model"],
            "language": data["bench"]["tts"]["language"], "generation": data["bench"]["tts"]["generation"],
            "utterances": dict(sorted(utterances.items()))}


# --- step 2: the timeline -----------------------------------------------------------------------

def take_duration(asset: str) -> float:
    info = sf.info(asset)
    return info.frames / info.samplerate


def environment(room: dict, rng, bench: dict) -> tuple:
    """(environment, device on a surface?) The room, its furniture and where the device can be: lying on
    one of the room's `mic_on` surfaces (bench.yaml > device.on_surface.p) or held by the user."""
    device = bench["device"]
    if room.get("outdoor"):
        return {"type": "outdoor", "mic_m": device["outdoor_mic_m"], "planes": room["planes"]}, False
    dims = [round(uniform(rng, axis), 2) for axis in room["dims_m"]]
    clear = [min(device["wall_clearance_m"], d / 2 - 0.05) for d in dims[:2]]
    boxes = furniture.layout(room.get("furniture", []), bench["furniture"], dims, rng)
    env = {"type": "indoor", "dims_m": dims, "rt60_s": room["rt60_s"], "max_order": device["max_order"],
           "mic_region_m": [[clear[0], round(dims[0] - clear[0], 2)],
                            [clear[1], round(dims[1] - clear[1], 2)], device["mic_height_m"]],
           "furniture": boxes,
           "furniture_acoustics": {"surfaces": bench["surfaces"], "occlusion": bench["occlusion"]}}
    surfaces = [b for b in boxes if b["name"] in room.get("mic_on", [])]
    on_surface = bool(surfaces) and rng.random() < device["on_surface"]["p"]
    if on_surface:
        box = surfaces[int(rng.integers(len(surfaces)))]
        env["mic_region_m"] = furniture.top_region(box, lift=(0.02, 0.03))
        env["mic_on"] = box["name"]
    return env, on_surface


def position(at: str, outdoor: bool, bench: dict, klass: str = None, env: dict = None) -> dict:
    """Where a source sits, plus what it passes through on the way in. Outdoors there are no walls
    to be behind, so anything 'behind a door' or 'next door' is simply further off; a sound that is
    only ever heard from far away (thunder, a civil-defence siren) is put at its real distance.
    `on:X` / `by:X` put it on top of / just in front of a piece of furniture of the sample's room."""
    if at.startswith(("on:", "by:")):
        box = None if outdoor else furniture.find((env or {}).get("furniture"), at[3:])
        if box is None:
            return dict(bench["positions"]["near"])
        region = furniture.top_region(box) if at.startswith("on:") else furniture.front_region(box, env["dims_m"])
        return {"region_m": region}
    spec = dict(bench["positions"][at])
    far = bench["far_classes"].get(klass)
    if outdoor and (spec.get("on_wall") or (far and at in ("far", "outside"))):
        spec = dict(bench["positions"]["far"])
        if far:
            spec["distance_m"] = far
    shaped = {}
    if "transmission" in spec:
        shaped["transmission"] = bench["transmission"][spec.pop("transmission")]
    if spec.pop("loudspeaker", False):
        shaped["loudspeaker"] = bench["loudspeaker"]
    return {**spec, **shaped}


def at_words(at: str) -> str:
    if at.startswith("on:"):
        return f"on the {at[3:].replace('_', ' ')}"
    if at.startswith("by:"):
        return f"by the {at[3:].replace('_', ' ')}"
    return AT_WORDS[at]


def loudness_limits(b: dict, bench: dict, rng) -> dict:
    """How loud the limiter lets a source be against the user at the mic: an alarm may stand out, a
    public-address announcement is always loud; another voice or an ordinary sound stays under the
    user, who is the one nearest the device. Drawn per source, so samples are not all alike."""
    device = bench["device"]
    if b.get("pa"):
        return {"ceiling_db": device["announce"]["ceiling_db"], "floor_db": uniform(rng, device["announce"]["floor_db"])}
    if b.get("class") in device["alarm_classes"]:
        return {"ceiling_db": uniform(rng, device["alarm_ceiling_db"])}
    return {"ceiling_db": uniform(rng, device["voice_ceiling_db" if b["kind"] == "voice" else "sound_ceiling_db"])}


def spreading_db(at: str, outdoor: bool, klass: str, rng, bench: dict) -> float:
    """dB lost between a source and the wall it comes through, for sources behind one indoors.

    The renderer puts such a source on the wall - that is where its sound enters the room - so the
    distance from the real source to that wall has to be taken off its level here.
    """
    if outdoor or at not in bench["beyond_m"]:
        return 0.0
    far = bench["far_classes"].get(klass) if at == "outside" else None
    return round(20 * math.log10(uniform(rng, far or bench["beyond_m"][at])), 1)


def level_of(klass: str, data: dict) -> float:
    return data["bench"]["levels"][klass]


def unlevelled(data: dict) -> list:
    """Event classes the scenarios use that have no level - caught before anything is built."""
    used = {c for spec in data["scenarios"].values() for b in spec["beats"] if isinstance(b, dict) and "s" in b
            for c in (b["s"] if isinstance(b["s"], list) else [b["s"]])}
    used |= set(data["requests"]["nonverbal"].values())
    return sorted(used - set(data["bench"]["levels"]))


def beats_of(p: dict, data: dict, pools: dict, clip_dur: dict, take_len) -> list:
    """The scenario's beats for this sample, each with how long it holds the timeline (`span`).

    A recording is chosen by (class, variant, how many of that class came before), not by where the
    beat sits, so paired rows that share a sound - INI-13's kettle and INP-01's kettle - hear the
    same recording of it.
    """
    timing, spec, idx = data["bench"]["timing"], data["scenarios"][p["row"]["id"]], p["k"]
    rng = rng_for(f"bench-beats:{p['pair_key']}", data["config"]["master_seed"])
    seen = {}

    group_offset = data["group_index"][p["group"]] * 7

    def recording(klass: str, turn: int = None) -> str:
        """Variant k walks through every recording of the class, in an order of its own (a fixed
        shuffle per class), from a point set by the pair group - never by row, so paired rows hear the
        same recording. A second occurrence in one sample takes the next one along."""
        n = seen.get(klass, 0)
        seen[klass] = n + 1
        pool = pools[klass]
        order = rng_for(f"bench-clips:{klass}", data["config"]["master_seed"]).permutation(len(pool))
        return pool[int(order[((idx if turn is None else turn) + group_offset + n) % len(pool)])]

    beats = []
    for raw in spec["beats"]:
        if raw == "req":
            beats.append({"kind": "user", "asset": p["request"]["asset"], "is_request": True,
                          "text": p["request"]["text"], "emotion": p["request"]["emotion"],
                          "span": take_len(p["request"]["asset"])})
            continue
        beat = dict(raw)
        if "pause" in beat:
            beats.append({"kind": "pause", "span": uniform(rng, timing["pause_s"]), "ov": beat.get("ov")})
        elif "say" in beat:
            line = p["lines"][beat["say"]]
            if line["nonverbal"]:
                klass = line["nonverbal"]
                uid = recording(klass)
                one = min(clip_dur[uid], timing["nonverbal_max_s"])
                beats.append({"kind": "sound", "class": klass, "uid": uid, "role": "user_sound", "at": "user",
                              "excerpt_start_s": getattr(clip_dur[uid], "lead", 0.0),
                              "clip_s": one, "repeat_gap_s": 0.0, "span": one, "ov": beat.get("ov")})
            elif line["speaker"] == "user":
                beats.append({"kind": "user", "asset": line["asset"], "text": line["text"],
                              "emotion": line["emotion"], "span": take_len(line["asset"]), "ov": beat.get("ov")})
            else:
                beats.append({"kind": "voice", "asset": line["asset"], "at": beat.get("at", "near"),
                              "style": line["style"], "speaker": line["speaker"], "text": line["text"],
                              "emotion": line["emotion"], "span": take_len(line["asset"]), "ov": beat.get("ov"),
                              "pa": line["style"] == "announce"})
        else:
            options = beat["s"] if isinstance(beat["s"], list) else [beat["s"]]
            klass = options[idx % len(options)]
            uid = recording(klass, idx // len(options))   # alternating classes: count each one's own turns
            lasts = beat.get("lasts", "clip")
            one = min(clip_dur[uid], timing["clip_max_s"], beat.get("max_s", math.inf))
            repeat = beat.get("repeat", 1)
            gap = uniform(rng, timing["repeat_gap_s"])
            span = (uniform(rng, timing["loop_lead_s"]) if lasts != "clip" else repeat * one + (repeat - 1) * gap)
            beats.append({"kind": "sound", "class": klass, "uid": uid, "role": "event",
                          "excerpt_start_s": getattr(clip_dur[uid], "lead", 0.0),
                          "at": beat.get("at", "near"), "lasts": lasts, "clip_s": one, "repeat": repeat,
                          "repeat_gap_s": gap, "gain_db": beat.get("gain_db", 0.0), "span": span,
                          "ov": beat.get("ov"), "pa": klass in data["bench"]["device"]["announce_classes"],
                          "late": lasts == "end" and klass in timing["late_onset"]["classes"]})
    return beats


def lay_out(beats: list, rng, timing: dict) -> float:
    """Give every beat its start and end in place; return the sample's duration.

    A beat starts a gap after everything before it has had its turn, or - with `ov` - part-way
    into the beat just before it. A continuous sound with `lasts: next` stops shortly before the
    next beat that does not overlap it; with `lasts: end` it runs to the end of the file.
    """
    cursor, prev = uniform(rng, timing["lead_in_s"]), None
    for beat in beats:
        if beat.get("ov") and prev is not None:
            beat["start"] = prev["start"] + uniform(rng, timing["overlap_frac"]) * prev["span"]
        elif beat.get("is_request") and prev is not None and prev.get("pa") \
                and rng.random() < timing["barge_in"]["p"]:
            # People do not wait for a loudspeaker to finish: the request runs over its last part.
            beat["start"] = prev["start"] + (1 - uniform(rng, timing["barge_in"]["overlap_frac"])) * prev["span"]
        elif beat.get("is_request") and prev is not None and prev.get("late") \
                and rng.random() < timing["late_onset"]["p"] \
                and beat["span"] - timing["late_onset"]["min_cover_s"] >= timing["late_onset"]["after_s"][0]:
            # The alarm goes off once the user has started talking: the request takes its slot. It
            # still has to sound across most of the request, so a short one gets it sooner.
            late = timing["late_onset"]
            after = min(uniform(rng, late["after_s"]), beat["span"] - late["min_cover_s"])
            beat["start"] = prev["start"]
            prev["start"] = beat["start"] + after
            prev["late_onset"] = True
        else:
            beat["start"] = cursor
        cursor = max(cursor, beat["start"] + beat["span"] + uniform(rng, timing["gap_s"]))
        prev = beat
    for i, beat in enumerate(beats):
        if beat.get("lasts") == "next":
            following = next(b for b in beats[i + 1:] if not b.get("ov"))
            beat["end"] = following["start"] - uniform(rng, timing["stop_before_s"])
        elif beat.get("lasts") != "end":
            beat["end"] = beat["start"] + beat["span"]
    request = next(b for b in beats if b.get("is_request"))
    duration = max(b["end"] for b in beats if b.get("lasts") != "end") + uniform(rng, timing["tail_s"])
    if any(b.get("lasts") == "end" for b in beats):
        duration = max(duration, request["start"] + request["span"] + timing["loop_until_end_min_s"])
    for beat in beats:
        if beat.get("lasts") == "end":
            beat["end"] = duration
        beat["start"], beat["end"] = round(beat["start"], 3), round(beat["end"], 3)
    return round(duration, 3)


def check(beats: list, duration: float) -> list:
    """What the labels rely on, stated so QC can verify it on the rendered recipe independently."""
    request = next(b for b in beats if b.get("is_request"))
    req = [request["start"], round(request["start"] + request["span"], 3)]
    assert 0 < req[0] and req[1] <= duration, "request must lie inside the sample"
    checks = []
    for i, b in enumerate(beats):
        if b.get("lasts") == "next":
            following = next(x for x in beats[i + 1:] if not x.get("ov"))
            assert b["end"] < following["start"] and b["end"] - b["start"] >= 1.0, b
            checks.append({"class": b["class"], "onset_s": b["start"], "ends_by_s": following["start"]})
        elif b.get("lasts") == "end":
            # Sounding across the request - or, started late, from early in it to past its end.
            assert b["start"] < req[0] or (b.get("late_onset") and b["start"] <= req[1] - 1.0), b
            checks.append({"class": b["class"], "onset_s": b["start"], "covers_s": [max(req[0], b["start"]), req[1]]})
    return checks


def event_specs(beats: list, data: dict, outdoor: bool, rng, env: dict = None) -> tuple:
    """(user takes, events) as the sampler reads them."""
    bench, device = data["bench"], data["bench"]["device"]
    user_at = {"distance_m": device["outdoor_mouth_distance_m" if outdoor else "mouth_distance_m"],
               "height_m": [1.0, 1.6]}
    takes, events = [], []
    for b in beats:
        if b["kind"] == "user":
            take = {"asset": b["asset"], "onset_s": b["start"]}
            if not b.get("is_request"):
                # Said to someone else: the user turns away from the device, so it is further and duller.
                aside = device["aside"]
                take.update(aside=True, mouth_distance_m=aside["mouth_distance_m"],
                            gain_db=uniform(rng, aside["gain_db"]))
            takes.append(take)
        elif b["kind"] == "voice":
            level = bench["styles"][b["style"]]["level_db"] - spreading_db(b["at"], outdoor, None, rng, bench)
            where = position(b["at"], outdoor, bench, env=env)
            if b.get("pa"):
                where["loudspeaker"] = bench["loudspeaker"]     # an announcement always comes over a PA
            events.append({"asset": b["asset"], "role": "voice", "level_db": round(level, 1),
                           "onset_s": [[b["start"], b["start"]]], "exact": True, "excerpt_start_s": 0.0,
                           **where, **loudness_limits(b, bench, rng)})
        elif b["kind"] == "sound":
            where = user_at if b["at"] == "user" else position(b["at"], outdoor, bench, b["class"], env)
            level = (level_of(b["class"], data) + b.get("gain_db", 0.0)
                     - (0.0 if b["at"] == "user" else spreading_db(b["at"], outdoor, b["class"], rng, bench)))
            common = {"class": b["class"], "uids": [b["uid"]], "role": b["role"], "level_db": round(level, 1),
                      **where, **loudness_limits(b, bench, rng)}
            if b.get("lasts", "clip") == "clip":
                for r in range(b.get("repeat", 1)):
                    onset = round(b["start"] + r * (b["clip_s"] + b["repeat_gap_s"]), 3)
                    events.append({**common, "onset_s": [[onset, onset]], "exact": True,
                                   "excerpt_start_s": b.get("excerpt_start_s", 0.0), "dur_s": round(b["clip_s"], 3)})
            else:
                events.append({**common, "loop": True, "onset_s": [[b["start"], b["start"]]], "end_s": b["end"]})
    return takes, events


def beds_of(p: dict, data: dict, room: dict, outdoor: bool) -> list:
    spec, bench = data["scenarios"][p["row"]["id"]], data["bench"]
    entries = spec.get("amb") or [room["bed"]]
    beds = []
    for i, entry in enumerate(entries):
        klass, at = (entry, None) if isinstance(entry, str) else (entry["c"], entry.get("at"))
        shaped = {}
        if at and not outdoor and "transmission" in bench["positions"][at]:
            # A bed's level is already what is heard in the room; the wall only changes its colour.
            kind = bench["transmission"][bench["positions"][at]["transmission"]]
            shaped["transmission"] = {"cutoff_hz": kind["cutoff_hz"], "loss_db": 0.0}
        beds.append({"class": klass, "prob": 1.0, "diffuse": True, "ambient_offset_db": bench["bed_offsets_db"][i],
                     "distance_m": [1, 1], "height_m": [1.4, 1.4], **shaped})
    return beds


# Where a sound comes from, in words, for the per-sample description.
AT_WORDS = {"close": "right next to the phone", "near": "nearby", "door": "at the door",
            "window": "against the window", "next_room": "from another room", "beyond_door": "from behind the door",
            "outside": "from outside", "overhead": "over a public-address loudspeaker", "far": "far away",
            "user": "from the user"}


def sound_phrase(klass: str, data: dict) -> str:
    return data["content"]["sounds"].get(klass) or klass.replace("_", " ")


def describe(p: dict, beats: list, beds: list, ambient: float, delivery, duration: float, data: dict) -> str:
    """What can be heard in the sample, in order, in plain English - for evaluating a text-only model
    on the same sample. It states only what is audible (sounds, who says what, when), never a label."""
    row = p["row"]
    loudness = {"loud": ", loud enough to drown out normal speech", "quiet": ", very quiet"}.get(delivery, "")
    bed_words = [sound_phrase(b["class"], data) + (" through the wall" if "transmission" in b else "") for b in beds]
    parts = [f"Setting: {row['place_detail']} ({p['place']}).",
             f"Background: {', '.join(bed_words)} (about {ambient:.0f} dB SPL{loudness})."]
    for b in sorted(beats, key=lambda x: x["start"]):
        at = f"At {b['start']:.1f} s"
        if b["kind"] == "user":
            to = " to the assistant" if b.get("is_request") else ""
            parts.append(f'{at}, the user says{to} ({b["emotion"]}): "{b["text"]}"')
        elif b["kind"] == "voice":
            where = "over a public-address loudspeaker" if b.get("pa") and b["at"] != "overhead" else at_words(b["at"])
            parts.append(f'{at}, {b["speaker"]} ({where}, {b["style"]}) says ({b["emotion"]}): "{b["text"]}"')
        elif b["kind"] == "pause":
            parts.append(f"{at}, silence for {b['span']:.1f} s.")
        elif b["role"] == "user_sound":
            parts.append(f"{at}, the user makes a sound: {sound_phrase(b['class'], data)}.")
        else:
            words = f"{at}, {sound_phrase(b['class'], data)} {at_words(b['at'])}"
            if b.get("repeat", 1) > 1:
                words += f", {b['repeat']} times"
            if b.get("gain_db", 0.0) <= -6:
                words += ", faintly"
            if b.get("lasts") == "end":
                words += ", and it keeps going to the end of the recording"
            elif b.get("lasts") == "next":
                words += f", until it stops at {b['end']:.1f} s"
            parts.append(words + ".")
    parts.append(f"The recording ends at {duration:.1f} s.")
    return " ".join(parts)


def build_variant(p: dict, data: dict, pools: dict, clip_dur: dict, take_len=take_duration) -> dict:
    """One sample's scene. Random draws come from streams named by the pair key, one per purpose,
    so paired rows draw the same room, lead-in and placement even where their beats differ."""
    bench, spec, seed = data["bench"], data["scenarios"][p["row"]["id"]], data["config"]["master_seed"]
    room = bench["rooms"][p["room"]]
    outdoor = bool(room.get("outdoor"))
    beats = beats_of(p, data, pools, clip_dur, take_len)
    duration = lay_out(beats, rng_for(f"bench-time:{p['pair_key']}", seed), bench["timing"])
    checks = check(beats, duration)
    rng_env = rng_for(f"bench-env:{p['pair_key']}:{p['room']}", seed)
    environment_, on_surface = environment(room, rng_env, bench)
    takes, events = event_specs(beats, data, outdoor, rng_for(f"bench-level:{p['pair_key']}", seed), environment_)
    delivery = spec.get("delivery")
    ambient = (round(uniform(rng_env, bench["delivery_ambient_db"][delivery]), 1) if delivery
               else room["ambient_db"])
    snr_floor = uniform(rng_env, bench["device"]["snr_floor_db"])
    beds = beds_of(p, data, room, outdoor)
    row = p["row"]
    return {"uid": p["uid"], "seed_key": p["pair_key"], "folder": p["folder"], "duration_s": duration,
            "fade_out_s": bench["timing"]["fade_out_s"], "ambient_db_spl": ambient,
            "snr_floor_db": snr_floor, "event_ceiling_db": bench["device"]["event_ceiling_db"], "physical_levels": True,
            "voice_floor_over_bed_db": bench["device"]["voice_floor_over_bed_db"],
            "effort_db": bench["styles"]["quiet"]["effort_db"] if p["quiet"] else 0.0,
            "environment": environment_,
            "speech": {**({k: bench["device"]["on_surface"][k] for k in ("mouth_distance_m", "mouth_height_m")}
                          if on_surface else
                          {"mouth_distance_m": bench["device"]["outdoor_mouth_distance_m" if outdoor else "mouth_distance_m"]}),
                       "segments": takes},
            "beds": beds, "events": events,
            "bench": {"id": row["id"], "section": row["section"], "place": p["place"],
                      "place_detail": row["place_detail"], "room": p["room"], "scenario": row["scenario"],
                      "labels": row["labels"], "counterfactual": row["counterfactual"], "variant": p["k"],
                      "split": p["split"], "pair_group": p["group"],
                      "paired_rows": sorted(set(p["group"].split("+")) - {row["id"]}),
                      "note": row.get("note"),
                      "user_request": {"type": p["request"]["type"], "text": p["request"]["text"],
                                       "voice": p["user_voice"], "emotion": p["request"]["emotion"],
                                       "intensity": p["request"]["intensity"],
                                       "content_key": p["request"]["content_key"]},
                      "speech_in_audio": [{"speaker": ln["speaker"], "text": ln["text"] or ln["source_text"],
                                           "source_text": ln["source_text"], "emotion": ln["emotion"],
                                           "voice": ln["take"]["voice"] if ln["take"] else None,
                                           "material": ln["nonverbal"]} for ln in p["lines"]],
                      "timeline": [{k: b[k] for k in ("kind", "class", "speaker", "text", "start", "end") if k in b}
                                   | ({"request": True} if b.get("is_request") else {}) for b in beats],
                      "checks": checks,
                      "description": describe(p, beats, beds, ambient, delivery, duration, data)}}


def classes_needed(plans: list, data: dict) -> set:
    """Every material class the samples being built will ask for."""
    needed = set()
    for p in plans:
        spec = data["scenarios"][p["row"]["id"]]
        for b in spec["beats"]:
            if isinstance(b, dict) and "s" in b:
                needed |= set(b["s"] if isinstance(b["s"], list) else [b["s"]])
        amb = spec.get("amb") or [data["bench"]["rooms"][p["room"]]["bed"]]
        needed |= {e if isinstance(e, str) else e["c"] for e in amb}
        needed |= {ln["nonverbal"] for ln in p["lines"] if ln["nonverbal"]}
    return needed


def material(config: dict, blocklist: set = frozenset()) -> tuple:
    """(pools of recordings per class, {uid: seconds usable}) without the ones the review blocked, clean
    material first (vrda.render.prefer_clean). A clean clip is cut to its sound already; a downloaded one is a
    whole recording, so a one-shot event from it starts just before the recording first sounds."""
    manifest = pd.read_parquet(config["paths"]["manifest"])
    manifest = prefer_clean(manifest[~manifest.uid.astype(str).isin(blocklist)])
    pools = {k: sorted(g.uid) for k, g in manifest.groupby("class")}
    clips = {}
    for r in manifest.itertuples():
        spans = json.loads(r.active_spans) if isinstance(getattr(r, "active_spans", None), str) else []
        strong = [s for s in spans if len(s) < 3 or s[2] >= STRONG_SPAN_DB] or spans
        lead = 0.0 if r.batch == "clean_material" or not strong else round(max(0.0, strong[0][0] - SPAN_PAD_S), 3)
        clips[r.uid] = ClipLen(r.duration_on_disk - lead, lead)
    return pools, clips


class ClipLen(float):
    """Seconds of a recording usable from `lead` on (a float, so it reads as the clip's length)."""
    def __new__(cls, seconds: float, lead: float = 0.0):
        obj = super().__new__(cls, seconds)
        obj.lead = lead
        return obj


def preflight(plans: list, data: dict, pools: dict, clip_dur: dict) -> list:
    """Build every sample with a stand-in length for each take and run the sampler on it.

    Nothing is written and no audio is read. It catches, before hours of TTS, what would otherwise
    stop the scene step or the render partway through: a class with no recordings or no level, a
    timeline that breaks a label's timing, a position the sampler cannot place.
    """
    nominal = data["bench"]["preflight_take_s"]
    clips = clip_table(pd.read_parquet(data["config"]["paths"]["manifest"]))
    problems = []
    for p in plans:
        try:
            variant = build_variant(p, data, pools, clip_dur, take_len=lambda _: nominal)
            spoken = [t["asset"] for t in variant["speech"]["segments"]] + [e["asset"] for e in variant["events"] if "asset" in e]
            assets = {a: {"duration_s": nominal, "pauses": []} for a in spoken}
            sample_recipe(p["uid"], {"name": p["row"]["id"], **variant}, data["config"], clips, assets)
        except (AssertionError, KeyError, ValueError, StopIteration) as err:
            problems.append(f"{p['uid']}: {type(err).__name__} {err}")
    return problems


def plan_table(plans: list) -> pd.DataFrame:
    """What will be generated, one row per sample - readable before a single take exists."""
    return pd.DataFrame([{
        "sample_id": p["uid"], "scenario_id": p["row"]["id"], "section": p["row"]["section"],
        "place": p["place"], "folder": p["folder"], "room": p["room"], "scenario": p["row"]["scenario"],
        **{f"label_{k}": v for k, v in p["row"]["labels"].items()},
        "split": p["split"], "pair_group": p["group"],
        "user_request": p["request"]["text"], "request_emotion": p["request"]["emotion"], "user_voice": p["user_voice"],
        "other_speech": " | ".join(f"{ln['speaker']} [{ln['emotion'] or '-'}]: {ln['text'] or '(' + ln['nonverbal'] + ')'}"
                                   for ln in p["lines"]),
        "tts_lines": 1 + sum(1 for ln in p["lines"] if ln["asset"])} for p in plans])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("speech", "check", "scenes"),
                        help="speech: what the TTS must say, plus the sample plan; check: build every sample "
                             "without audio to catch problems early; scenes: the real timelines, after the TTS")
    parser.add_argument("--config", default="conf/config.yaml")
    parser.add_argument("--only", nargs="*", help="sample ids or scenario ids (a pilot)")
    args = parser.parse_args()

    data = load(Path(args.config).resolve().parent)
    if unlevelled(data):
        raise SystemExit(f"conf/bench/bench.yaml > levels is missing: {', '.join(unlevelled(data))}")
    plans = all_plans(data, set(args.only or []))
    if args.step == "speech":
        doc = speech_config(plans, data)
        header = "# Generated by tools/build_bench.py speech - do not edit by hand.\n"
        Path(SPEECH_CONFIG).write_text(header + yaml.dump(doc, Dumper=PlainDumper, sort_keys=False,
                                                          allow_unicode=True, width=120), encoding="utf-8")
        plan_table(plans).to_csv(PLAN_CSV, index=False)
        covered = sum(1 for p in plans if content_item(data, "requests", p["request"]["content_key"], p["k"]))
        print(f"{len(doc['utterances'])} takes (shared within pairs) for {len(plans)} samples -> {SPEECH_CONFIG}, {PLAN_CSV}; "
              f"requests from content.yaml: {covered}/{len(plans)}")
        return

    pools, clip_dur = material(data["config"], data["blocklist"])
    missing = sorted(c for c in classes_needed(plans, data) if not pools.get(c))
    if missing:
        raise SystemExit(f"no material yet for: {', '.join(missing)}")
    if args.step == "check":
        problems = preflight(plans, data, pools, clip_dur)
        for line in problems[:20]:
            print("  ", line)
        print(f"check: {len(plans) - len(problems)}/{len(plans)} samples buildable" + ("" if problems else " - ready"))
        raise SystemExit(1 if problems else 0)

    # The scene folder holds exactly what the next render will render - a pilot after a full run
    # must not render the full run's leftovers again.
    out = Path(SCENE_DIR)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.yaml"):
        stale.unlink()
    by_scenario = {}
    for p in plans:
        by_scenario.setdefault(p["row"]["id"], []).append(build_variant(p, data, pools, clip_dur))
    for sid, variants in by_scenario.items():
        header = f"# {sid} - generated by tools/build_bench.py scenes, do not edit by hand.\n"
        (out / f"{sid}.yaml").write_text(header + yaml.dump({"name": sid, "variants": variants}, Dumper=PlainDumper,
                                                            sort_keys=False, allow_unicode=True, width=130),
                                         encoding="utf-8")
    print(f"{sum(len(v) for v in by_scenario.values())} samples, {len(by_scenario)} scenarios -> {out}")


if __name__ == "__main__":
    main()

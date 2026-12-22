"""uid -> Recipe (plain JSON). Uses metadata only - the material and speech manifests - never audio."""
import hashlib

import numpy as np

from vrda.furniture import inside

PLACE_TRIES = 64


def _free(pos, env: dict, cfg: dict) -> bool:
    """Inside the room (clear of the walls) and not inside a piece of furniture."""
    margin = cfg["acoustics"]["wall_margin_m"]
    dims = np.asarray(env["dims_m"])
    return bool(np.all(pos >= margin) and np.all(pos <= dims - margin)) and not inside(pos, env["furniture"])


def rng_for(uid: str, master_seed: int) -> np.random.Generator:
    h = hashlib.blake2b(f"{master_seed}:{uid}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def seed_for(key: str, master_seed: int) -> int:
    """An integer seed for a tool that takes one (the TTS), derived from a name the same way as
    rng_for: any one item can be regenerated on its own and comes out the same."""
    h = hashlib.blake2b(f"{master_seed}:{key}".encode(), digest_size=4).digest()
    return int.from_bytes(h, "big")


def uniform(rng, lo_hi) -> float:
    return round(float(rng.uniform(*lo_hi)), 4)


def pick(rng, items) -> str:
    items = sorted(items)
    return items[int(rng.integers(len(items)))]


def vec(values) -> list:
    return [round(float(v), 4) for v in values]


def wall_point(rng, spec: dict, env: dict, cfg: dict) -> list:
    """A point just inside one of the four walls - a door, a window, the wall to the next room.

    It stays `wall_margin_m` inside the room because the image-source model needs every source
    strictly within it; what is on the far side of the wall is modelled by `transmission` instead.
    """
    dims, margin = np.asarray(env["dims_m"]), cfg["acoustics"]["wall_margin_m"]
    pos = [uniform(rng, (margin, dims[0] - margin)), uniform(rng, (margin, dims[1] - margin)),
           uniform(rng, spec["height_m"])]
    axis, far_side = int(rng.integers(2)), bool(rng.integers(2))
    pos[axis] = dims[axis] - margin if far_side else margin
    return vec(pos)


def sample_position(rng, spec: dict, env: dict, mic: np.ndarray, cfg: dict) -> list:
    """A box `region_m`, a point on a wall (`on_wall`), or `distance_m` from the mic at random
    azimuth and `height_m`."""
    furnished = env["type"] == "indoor" and env.get("furniture") is not None
    if "region_m" in spec:
        pos = vec(uniform(rng, axis) for axis in spec["region_m"])
        for _ in range(PLACE_TRIES if furnished else 0):
            if not inside(pos, env["furniture"]):
                break
            pos = vec(uniform(rng, axis) for axis in spec["region_m"])
        return pos
    if spec.get("on_wall"):
        pos = wall_point(rng, spec, env, cfg)
        for _ in range(PLACE_TRIES if furnished else 0):
            if not inside(pos, env["furniture"]):   # a door is not behind the wardrobe
                break
            pos = wall_point(rng, spec, env, cfg)
        return pos
    if furnished:
        # Drawn until the spot is free, rather than pushed into the wall: a source 'near' in a small
        # room is at a real distance on a free spot, not squashed into a corner.
        for _ in range(PLACE_TRIES):
            distance, azimuth = uniform(rng, spec["distance_m"]), rng.uniform(0, 2 * np.pi)
            pos = np.array([mic[0] + distance * np.cos(azimuth), mic[1] + distance * np.sin(azimuth),
                            uniform(rng, spec["height_m"])])
            if _free(pos, env, cfg):
                return vec(pos)
    distance, azimuth = uniform(rng, spec["distance_m"]), rng.uniform(0, 2 * np.pi)
    pos = np.array([mic[0] + distance * np.cos(azimuth), mic[1] + distance * np.sin(azimuth),
                    uniform(rng, spec["height_m"])])
    if env["type"] == "indoor":
        margin = cfg["acoustics"]["wall_margin_m"]
        pos = np.clip(pos, margin, np.asarray(env["dims_m"]) - margin)
    return vec(pos)


def sample_environment(rng, spec: dict) -> dict:
    env = {k: v for k, v in spec.items() if k not in ("mic_m", "mic_region_m", "rt60_s")}
    if spec["type"] == "indoor":
        env["rt60_s"] = uniform(rng, spec["rt60_s"])
        env["mic_m"] = vec(uniform(rng, axis) for axis in spec["mic_region_m"])
        # A held phone is not inside the wardrobe; a phone lying on a table is drawn on its top.
        for _ in range(PLACE_TRIES if spec.get("furniture") else 0):
            if not inside(env["mic_m"], spec["furniture"]):
                break
            env["mic_m"] = vec(uniform(rng, axis) for axis in spec["mic_region_m"])
    else:
        env["mic_m"] = vec(spec["mic_m"])
    return env


def speech_to_noise(rng, ambient_db: float, mouth_distance: float, cfg: dict, effort_db: float = 0.0) -> float:
    """SNR the mic would see, capped where a phone's gain control lifts a quiet room's floor."""
    return round(min(free_field_snr(rng, ambient_db, mouth_distance, cfg, effort_db), cfg["voice"]["max_snr_db"]), 4)


def free_field_snr(rng, ambient_db: float, mouth_distance: float, cfg: dict, effort_db: float = 0.0) -> float:
    """SNR the mic would see, from the ambient level rather than a number chosen by hand.

    People raise their voice in noise and hold the phone closer (the Lombard effect), so both the
    effort and the distance come from the room; `person_variation_db` is one person differing from
    another on the day.
    """
    voice = cfg["voice"]
    effort = (voice["casual_db_at_1m"] + effort_db
              + voice["lombard_slope"] * max(0.0, ambient_db - voice["lombard_threshold_db"]))
    at_mic = effort - 20 * np.log10(max(mouth_distance, 0.05))
    # A phone does not hand over the free-field ratio: its gain control rides the quiet parts up,
    # which is why a recording made in a silent room still has an audible floor (speech_to_noise).
    return at_mic - ambient_db + uniform(rng, voice["person_variation_db"])


def sample_talker(rng, spec: dict, env: dict, cfg: dict) -> list:
    """Mouth at `mouth_distance_m` from the mic, roughly level with it."""
    mic = np.asarray(env["mic_m"])

    def draw():
        d, azimuth = uniform(rng, spec["mouth_distance_m"]), rng.uniform(0, 2 * np.pi)
        # A held phone sits just under the mouth; one lying on a table has the talker sitting or
        # standing by it, the mouth at its own height (`mouth_height_m`).
        z = (uniform(rng, spec["mouth_height_m"]) if "mouth_height_m" in spec
             else mic[2] + uniform(rng, cfg["acoustics"]["mouth_above_mic_m"]))
        return np.array([mic[0] + d * np.cos(azimuth), mic[1] + d * np.sin(azimuth), z])

    pos = draw()
    if env["type"] == "indoor" and env.get("furniture") is not None:
        for _ in range(PLACE_TRIES):
            if _free(pos, env, cfg):
                return vec(pos)
            pos = draw()
    if env["type"] == "indoor":
        margin = cfg["acoustics"]["wall_margin_m"]
        pos = np.clip(pos, margin, np.asarray(env["dims_m"]) - margin)
    return vec(pos)


def recordings_in(sources: list) -> set:
    """Every recording the sources already use; a looped source uses one per segment."""
    return {part["uid"] for src in sources for part in (src.get("segments") or [src])}


def pick_clip(rng, clips: dict, spec: dict, placed: list) -> str:
    """A clip that fits what the scene asks of it, preferring one not heard yet in this scene.

    `clip_active_min` keeps events that must carry a whole gesture - a horn held through a drive-by -
    off clips that are mostly silence. `uids` names the clips outright, for classes whose material is
    mixed (bird_sound_outside holds crows, geese and bees next to the chirping a street scene wants).
    """
    lo, hi = spec.get("clip_dur_s", (0.0, np.inf))
    active_min = spec.get("clip_active_min", 0.0)
    allowed = [str(u) for u in spec["uids"]] if "uids" in spec else sorted(clips)
    fits = [uid for uid in allowed
            if lo <= clips[uid]["dur_s"] <= hi and clips[uid]["active_share"] >= active_min]
    if not fits:
        raise ValueError(f"no {spec['class']} clip lasts {lo}-{hi}s with active_share >= {active_min}")
    used = recordings_in(placed)
    return pick(rng, [uid for uid in fits if uid not in used] or fits)


SPAN_PAD_S = 0.1          # a sounding excerpt starts / ends this far outside the span it is cut from
STRONG_SPAN_DB = -10.0    # spans this close to the recording's loudest part are the sound itself


def sounding_excerpt(rng, clip: dict, room: float, xfade: float):
    """(start, length) of an excerpt that holds sound: one of the clip's active spans, padded. A mostly
    silent recording (a microwave humming with one beep in 25 s) is cut where it beeps, and chained span
    after span it beeps on - a random cut would land in the hum. None when the clip sounds throughout."""
    spans, dur = clip.get("spans") or [], clip["dur_s"]
    if not spans or sum(s[1] - s[0] for s in spans) >= 0.98 * dur:
        return None
    strong = [s for s in spans if len(s) < 3 or s[2] >= STRONG_SPAN_DB] or spans   # not a faint click
    a, b = strong[int(rng.integers(len(strong)))][:2]
    shortest = min(2 * xfade + 0.1, dur)                     # long enough to crossfade into and out of
    start = max(0.0, min(a - SPAN_PAD_S, dur - shortest))    # a span at the very end is cut a little earlier
    end = min(dur, max(b + SPAN_PAD_S, start + shortest))
    return round(start, 4), min(end - start, room)


def sample_loop(rng, clips: dict, spec: dict, duration: float, xfade: float, on_sound: bool = False) -> list:
    """Chain random excerpts of one class until the scene is covered, overlapping by `xfade`.
    `on_sound` (an alarm or a timer, not a background): every excerpt is cut where the recording sounds."""
    segments, t = [], 0.0
    while t < duration:
        uid = pick_clip(rng, clips, spec, segments)
        cut = sounding_excerpt(rng, clips[uid], duration - t + xfade, xfade) if on_sound else None
        if cut:
            start, length = cut
        else:
            length = min(clips[uid]["dur_s"], duration - t + xfade)
            start = uniform(rng, (0.0, clips[uid]["dur_s"] - length))
        if length <= xfade:
            raise ValueError(f"clip {uid} shorter than crossfade")
        segments.append({"uid": uid, "batch": clips[uid]["batch"], "onset_s": round(t, 4),
                         "start_s": start, "dur_s": round(length, 4)})
        t += length - xfade
    return segments


def room_for(window, placed: list, gap: float, limit: float) -> bool:
    """Is there anywhere left in the window once the sounds already placed have had their turn?"""
    busy = max((e["onset_s"] + e["dur_s"] + gap for e in placed), default=0.0)
    return max(window[0], busy) <= min(window[1], limit)


def free_onset(rng, window, placed: list, gap: float, what: str, limit: float, pauses=None) -> float:
    """Events run left to right: one starts no earlier than `gap` after the previous one ends.

    With `pauses` (the talker's silences, in scene time) the onset is drawn from the roomiest pause
    inside the window, so an event starts where the talker stops rather than across a word.
    """
    busy = max((e["onset_s"] + e["dur_s"] + gap for e in placed), default=0.0)
    lo, hi = max(window[0], busy), min(window[1], limit)
    if lo > hi:
        raise ValueError(f"{what}: onset window {window} is busy at {busy:.2f}s or past the scene end")
    inside = [(max(lo, a), min(hi, b)) for a, b in pauses or []]
    inside = [(a, b) for a, b in inside if b > a]
    if inside:
        lo, hi = max(inside, key=lambda g: g[1] - g[0])
    return uniform(rng, (lo, hi))


def sample_pass_by(rng, motion: dict, mic: np.ndarray, cpa_window):
    """One vehicle's straight line past the mic, as (position at scene time 0, velocity).

    It is level with the mic, `lane_offset_m` to one side, at a time drawn from `cpa_window`.
    Everything it sounds sits on this one trajectory, so level, air absorption and Doppler shift rise
    up to the pass and fall away.
    """
    speed = uniform(rng, motion["speed_kmh"]) / 3.6
    side = 1.0 if rng.random() < 0.5 else -1.0
    heading = 1.0 if rng.random() < 0.5 else -1.0
    closest = np.array([mic[0], mic[1] + side * uniform(rng, motion["lane_offset_m"]),
                        uniform(rng, motion["height_m"])])
    velocity = np.array([heading * speed, 0.0, 0.0])
    return vec(closest - velocity * uniform(rng, cpa_window)), vec(velocity)


def expand_events(rng, events: list) -> list:
    """`one_of` offers several things that could be going on nearby, each as its whole sequence of
    turns; a sample hears one of them from start to finish rather than a turn from each."""
    chosen = []
    for entry in events:
        if "one_of" in entry:
            chosen += entry["one_of"][int(rng.integers(len(entry["one_of"])))]
        else:
            chosen.append(entry)
    return chosen


def resolve_timing(spec: dict, speech_onset: float, speech_dur: float):
    """(onset windows, pass-by window) in scene time.

    `onset_frac` and `cpa_frac` are fractions of the talker's span, so one window means the same
    thing whatever the length of that particular request, which is what lets scenes be as long as
    the request and no longer. `onset_s` and `cpa_s` are plain scene time, for fixed-length scenes.
    """
    def absolute(pair):
        return [round(speech_onset + f * speech_dur, 4) for f in pair]

    windows = spec["onset_s"] if "onset_s" in spec else [absolute(w) for w in spec["onset_frac"]]
    motion = spec.get("motion", {})
    cpa = motion.get("cpa_s") or ("cpa_frac" in motion and absolute(motion["cpa_frac"])) or None
    return windows, cpa


def place_events(rng, spec: dict, clips: dict, env: dict, duration: float, cfg: dict, placed: list,
                 assets: dict, pauses: list, windows: list, cpa_window, speech_batch: str) -> list:
    """`placed` plus one event per window in `spec["onset_s"]`. Specs and windows are in time order.

    A spec names either a material `class` or an `asset` - a generated wav, for sounds no recording
    covers, such as a platform announcement or a bystander talking. A spec with `motion` is a single
    vehicle: one clip, one trajectory, sounding at each window, not two unrelated cars. `min_gap_s`
    overrides the scene-wide gap, for sounds that follow each other closely, such as a reply, and
    `exact` drops the gap rule entirely, for scenes whose timeline is written out by hand.
    """
    events, mic = [], np.asarray(env["mic_m"])
    # `assets` lists interchangeable recordings of the same thing - three platform announcements,
    # say - so the variants of one scenario do not all hear the identical take.
    choices = spec.get("assets") or ([spec["asset"]] if "asset" in spec else None)
    # A moving source keeps one trajectory, and one recording if it comes from the material store;
    # a moving asset (someone talking as they walk past) takes its recording from `choices`.
    moving = sample_pass_by(rng, spec["motion"], mic, cpa_window) if "motion" in spec else None
    moving_uid = pick_clip(rng, clips, spec, placed) if moving and not choices else None
    for window in windows:
        if spec.get("optional") and not room_for(window, placed + events,
                                                 spec.get("min_gap_s", cfg["scene"]["event_min_gap_s"]),
                                                 duration - cfg["scene"]["event_min_onset_room_s"]):
            break   # a later turn of an exchange the sample is simply too short to catch
        if choices:
            heard = recordings_in(placed + events)
            uid = pick(rng, [c for c in choices if c not in heard] or choices)
        else:
            uid = moving_uid or pick_clip(rng, clips, spec, placed + events)
        clip_dur = assets[uid]["duration_s"] if choices else clips[uid]["dur_s"]
        if spec.get("exact"):
            # A written timeline says when things happen; a splash has to land under the car, so the
            # rule that keeps drawn events apart does not apply here.
            onset = uniform(rng, window)
        else:
            onset = free_onset(rng, window, placed + events,
                               spec.get("min_gap_s", cfg["scene"]["event_min_gap_s"]), uid,
                               duration - cfg["scene"]["event_min_onset_room_s"],
                               pauses if spec.get("in_pause") else None)
        # `excerpt_start_s` points at the moment inside a recording that matters - a splash is a
        # second of build-up and then the hit, and a scripted scene needs the hit, not the build-up.
        start = spec["excerpt_start_s"] if "excerpt_start_s" in spec else None
        dur = round(min(clip_dur - (start or 0.0), duration - onset, spec.get("dur_s", np.inf)), 4)
        if start is None:
            start = uniform(rng, (0.0, max(clip_dur - dur, 0.0)))  # dur is rounded, can reach the end
        if moving:
            position, velocity = moving
        else:
            position, velocity = sample_position(rng, spec, env, mic, cfg), [0.0, 0.0, 0.0]
        events.append({"kind": "asset" if choices else "clip", "role": spec.get("role", "event"),
                       "class": spec.get("class", "generated_speech"), "uid": uid,
                       "batch": speech_batch if choices else clips[uid]["batch"],
                       "onset_s": onset, "start_s": start, "dur_s": dur, "level_db": spec["level_db"],
                       "position": position, "velocity": velocity, **source_shaping(spec)})
    return placed + events


def source_shaping(spec: dict) -> dict:
    """What happens to a sound before it reaches the room: a loudspeaker's band, a wall in the way.
    Carried into the recipe as numbers, so the renderer needs nothing but the recipe."""
    return {k: spec[k] for k in ("transmission", "loudspeaker", "ceiling_db", "floor_db") if k in spec}


def place_loop_event(rng, spec: dict, clips: dict, env: dict, cfg: dict, placed: list) -> list:
    """A sound that starts mid-scene and keeps going - an alarm, a running tap - until `end_s`.

    Chained from excerpts like a bed, but it starts and stops on the scene's timeline, and ends a
    crossfade early so its fade-out is over by `end_s` rather than spilling past it.
    """
    onset, xfade = spec["onset_s"][0][0], cfg["scene"]["bed_crossfade_s"]
    segments = sample_loop(rng, clips, spec, spec["end_s"] - onset - xfade, xfade, on_sound=True)
    for seg in segments:
        seg["onset_s"] = round(seg["onset_s"] + onset, 4)
    return placed + [{"kind": "loop", "role": spec.get("role", "event"), "class": spec["class"],
                      "level_db": spec["level_db"], "segments": segments,
                      "position": sample_position(rng, spec, env, np.asarray(env["mic_m"]), cfg),
                      "velocity": [0.0, 0.0, 0.0], **source_shaping(spec)}]


def sample_takes(rng, case: dict, env: dict, cfg: dict):
    """Several takes of one talker on a scripted timeline, plus how the carried mic moves with them."""
    takes = []
    for seg in case["speech"]["segments"]:
        spec = {**case["speech"], **seg}
        takes.append({"asset": seg["asset"], "onset_s": seg["onset_s"],
                      "gain_db": seg.get("gain_db", 0.0),
                      "position": sample_talker(rng, spec, env, cfg),
                      **({"aside": True} if seg.get("aside") else {})})
    speech = {"segments": takes}
    if "walk" in case["speech"]:
        speech["walk"] = {**case["speech"]["walk"], "phase_rad": round(float(rng.uniform(0, 2 * np.pi)), 4)}
    last = max(t["onset_s"] for t in takes)
    return speech, [], last


def sample_background(rng, case: dict, env: dict, cfg: dict, clips: dict, duration: float,
                      scene: dict, mic) -> list:
    """The beds of a scene, in the order the scene lists them."""
    sources = []
    for bed in case["beds"]:
        if rng.random() >= bed["prob"]:
            continue
        position = sample_position(rng, bed, env, mic, cfg)
        distance = float(np.linalg.norm(np.asarray(position) - mic))
        # A diffuse bed is not propagated, so its dry level is already the level at the ear; a placed
        # one has to be raised by the distance it will lose on the way in.
        spread = 0.0 if bed.get("diffuse") else 20 * np.log10(max(distance, 1.0))
        level = bed["level_db"] if "level_db" in bed else round(
            case["ambient_db_spl"] + bed["ambient_offset_db"] + spread, 2)
        sources.append({"kind": "loop", "role": "bed", "class": bed["class"], "level_db": level,
                        "diffuse": bed.get("diffuse", False),
                        "segments": sample_loop(rng, clips[bed["class"]], bed, duration,
                                                scene["bed_crossfade_s"]),
                        "position": position, "velocity": [0.0, 0.0, 0.0], **source_shaping(bed)})
    return sources


def sample_recipe(uid: str, case: dict, cfg: dict, clips: dict, assets: dict) -> dict:
    """`clips`: {class: {clip_uid: {dur_s, active_share}}}; `assets`: {path: {duration_s, pauses}}.

    `seed_key` in the case names the random stream instead of the uid - the benchmark gives variant k
    of a counterfactual pair one key, so both rows place the talker and pick excerpts alike.
    """
    rng = rng_for(case.get("seed_key", uid), cfg["master_seed"])
    scene = cfg["scene"]
    duration = case.get("duration_s", scene["duration_s"])   # the AAC scenes need room for longer requests
    env = sample_environment(rng, case["environment"])
    mic = np.asarray(env["mic_m"])

    if "segments" in case["speech"]:
        # A scripted scene: the talker speaks several times on a timeline the scene lays out, each
        # take at its own distance, and the whole thing rides the walk of whoever carries the phone.
        speech, pauses, speech_dur = sample_takes(rng, case, env, cfg)
        # How far the talker is when talking to the device; an aside said turned away does not count.
        facing = [t for t in speech["segments"] if not t.get("aside")] or speech["segments"]
        mouth_distance = float(np.mean([np.linalg.norm(np.asarray(t["position"]) - mic) for t in facing]))
        agc = 0.0
        if "snr_db" in case:
            snr = uniform(rng, case["snr_db"])
        else:
            free_field = free_field_snr(rng, case["ambient_db_spl"], mouth_distance, cfg, case.get("effort_db", 0.0))
            snr = round(min(free_field, cfg["voice"]["max_snr_db"]), 4)
            agc = round(free_field - snr, 4)       # how far the gain control lifted the floor
        # A floor, for sets whose request has to stay intelligible whatever the room is doing.
        snr = max(snr, case.get("snr_floor_db", -np.inf))
        sources = sample_background(rng, case, env, cfg, clips, duration, scene, mic)
        events = []
        for spec in expand_events(rng, case["events"]):
            if spec.get("loop"):
                events = place_loop_event(rng, spec, clips[spec["class"]], env, cfg, events)
                continue
            windows, cpa = resolve_timing(spec, 0.0, 1.0)
            events = place_events(rng, spec, clips[spec["class"]] if "class" in spec else None, env,
                                  duration, cfg, events, assets, pauses, windows, cpa, cfg["revision"])
        recipe = {"uid": uid, "case": case["name"], "revision": cfg["revision"],
                  "master_seed": cfg["master_seed"], "duration_s": duration, "snr_db": snr,
                  "ambient_db_spl": case.get("ambient_db_spl"), "fade_out_s": case.get("fade_out_s"),
                  "environment": env, "speech": speech, "sources": sources + events}
        if "event_ceiling_db" in case:
            recipe["event_ceiling_db"] = case["event_ceiling_db"]
        if case.get("physical_levels"):
            recipe["agc_db"] = agc
        if "voice_floor_over_bed_db" in case:
            recipe["voice_floor_over_bed_db"] = case["voice_floor_over_bed_db"]
        return recipe

    speech = assets[case["speech"]["asset"]]
    speech_dur = speech["duration_s"]
    margin = scene["speech_margin_s"]
    if "tail_s" in case:
        # Timed from the talking, not from the file: a take opens and closes with silence of its own,
        # and timing to the file would leave that silence on top of the lead-in and the tail.
        onset = round(max(uniform(rng, case["lead_in_s"]) - speech["speech_start_s"], 0.0), 4)
        duration = round(onset + speech["speech_end_s"] + uniform(rng, case["tail_s"]), 4)
    else:
        onset = uniform(rng, case["speech"].get("onset_s", (margin, duration - margin - speech_dur)))
        if onset < margin or onset + speech_dur > duration - margin:
            raise ValueError(f"{case['speech']['asset']} ({speech_dur:.2f}s) at {onset:.2f}s "
                             f"leaves under {margin}s margin")
    pauses = [[round(a + onset, 4), round(b + onset, 4)] for a, b in speech["pauses"]]
    speech = {"asset": case["speech"]["asset"], "onset_s": onset,
              "position": sample_talker(rng, case["speech"], env, cfg)}

    sources = []
    for bed in case["beds"]:
        if rng.random() < bed["prob"]:
            position = sample_position(rng, bed, env, mic, cfg)
            distance = float(np.linalg.norm(np.asarray(position) - mic))
            spread = 0.0 if bed.get("diffuse") else 20 * np.log10(max(distance, 1.0))
            level = bed["level_db"] if "level_db" in bed else round(
                case["ambient_db_spl"] + bed["ambient_offset_db"] + spread, 2)
            sources.append({"kind": "loop", "role": "bed", "class": bed["class"], "level_db": level,
                            "segments": sample_loop(rng, clips[bed["class"]], bed, duration, scene["bed_crossfade_s"]),
                            "position": position, "velocity": [0.0, 0.0, 0.0]})
    # Events are always drawn so the no-event flag does not shift the rest of the random stream.
    events = []
    for spec in expand_events(rng, case["events"]):
        pool = clips[spec["class"]] if "class" in spec else None
        windows, cpa_window = resolve_timing(spec, onset, speech_dur)
        events = place_events(rng, spec, pool, env, duration, cfg, events, assets, pauses,
                              windows, cpa_window, cfg["revision"])
    if rng.random() >= scene["p_no_event"]:
        sources += events

    mouth_distance = float(np.linalg.norm(np.asarray(speech["position"]) - mic))
    snr = (uniform(rng, case["snr_db"]) if "snr_db" in case
           else speech_to_noise(rng, case["ambient_db_spl"], mouth_distance, cfg))
    return {"uid": uid, "case": case["name"], "revision": cfg["revision"], "master_seed": cfg["master_seed"],
            "duration_s": duration, "snr_db": snr, "ambient_db_spl": case.get("ambient_db_spl"),
            "environment": env, "speech": speech, "sources": sources}

"""Recipe -> (mixture, speech, noise). Writes PCM16 stems with mixture == speech + noise sample-exact."""
import argparse
import json
import multiprocessing
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from vrda import acoustics
from vrda.level import active_power, event_level
from vrda.mix import mix
from vrda.sampler import sample_recipe

PCM16_MAX = 32767
SETS = ("bench", "catalogue", "scripted")
OUT_DIR = {"bench": "bench_out_dir", "catalogue": "catalogue_out_dir", "scripted": "scripted_out_dir"}


def samples(seconds: float, fs: int) -> int:
    return int(round(seconds * fs))


def fade(x: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    """Equal-power fades (uncorrelated signals keep constant power through a crossfade)."""
    x = x.copy()
    n_in, n_out = min(n_in, len(x)), min(n_out, len(x))
    if n_in:
        x[:n_in] *= np.sin(0.5 * np.pi * np.arange(n_in) / n_in)
    if n_out:
        x[-n_out:] *= np.cos(0.5 * np.pi * np.arange(1, n_out + 1) / n_out)
    return x


def place(track: np.ndarray, clip: np.ndarray, onset: int) -> None:
    end = min(len(track), onset + len(clip))
    track[onset:end] += clip[:end - onset]


def unit_power(x: np.ndarray, fs: int, active: bool) -> np.ndarray:
    """Normalise a dry source: active (P.56) level for intermittent sounds, RMS for continuous ones."""
    power = active_power(x, fs) if active else np.mean(x**2)
    return x / np.sqrt(power)


class Renderer:
    def __init__(self, cfg: dict, root: Path, pool: dict):
        self.cfg, self.root, self.pool = cfg, root, pool
        self.fs = cfg["sample_rate"]

    def excerpt(self, src: dict, uid: str, start_s: float, dur_s: float) -> np.ndarray:
        """Material clips come from the in-RAM pool; generated assets are read from disk by path."""
        audio = sf.read(self.root / uid, dtype="float64")[0] if src["kind"] == "asset" else self.pool[uid]
        start = samples(start_s, self.fs)
        return audio[start:start + samples(dur_s, self.fs)]

    def dry_signal(self, src: dict, n: int) -> np.ndarray:
        """Source signal at 1 m, on the scene timeline, scaled to its level_db.

        A bed is levelled over the whole scene. Anything else is levelled while it sounds: an alarm
        that starts halfway through is as loud as its level_db says from the moment it starts.
        """
        fs, scene = self.fs, self.cfg["scene"]
        track = np.zeros(n)
        if src["kind"] == "loop":
            xfade = samples(scene["bed_crossfade_s"], fs)
            for seg in src["segments"]:
                clip = self.excerpt(src, seg["uid"], seg["start_s"], seg["dur_s"])
                onset = samples(seg["onset_s"], fs)
                place(track, fade(clip, xfade if onset > 0 else 0, xfade if onset + len(clip) < n else 0), onset)
            track = unit_power(acoustics.shape_source(track, fs, src), fs, active=src["role"] != "bed")
        else:
            n_fade = samples(scene["event_fade_s"], fs)
            clip = fade(self.excerpt(src, src["uid"], src["start_s"], src["dur_s"]), n_fade, n_fade)
            place(track, unit_power(acoustics.shape_source(clip, fs, src), fs, active=True),
                  samples(src["onset_s"], fs))
        loss_db = src.get("transmission", {}).get("loss_db", 0.0)
        return track * 10 ** ((src["level_db"] - loss_db) / 20)

    def spatialize(self, tracks: list, positions: list, velocities: list, env: dict,
                   diffuse: list = None) -> list:
        """A `diffuse` source is left alone: an ambience surrounds the listener, and running it
        through distance loss and air absorption would smear a sound that has no single origin."""
        mic = np.asarray(env["mic_m"])
        diffuse = diffuse if diffuse is not None else [False] * len(tracks)
        if env["type"] == "outdoor":
            params = {**self.cfg["acoustics"], "planes": env["planes"]}
            return [x if d else acoustics.propagate_outdoor(x, np.asarray(p), np.asarray(v), mic, self.fs, params)
                    for x, p, v, d in zip(tracks, positions, velocities, diffuse)]
        if any(np.any(v) for v in velocities):
            raise ValueError("moving sources are only supported outdoors")
        placed = [p for p, d in zip(positions, diffuse) if not d]
        rirs = acoustics.indoor_rirs(env, mic, placed, self.fs) if placed else []
        if env.get("furniture"):
            rirs = [acoustics.furnish(h, p, mic, env["furniture"], self.fs, env["furniture_acoustics"])
                    for h, p in zip(rirs, placed)]
        rirs = iter(rirs)
        return [x if d else acoustics.convolve(x, next(rirs)) for x, d in zip(tracks, diffuse)]

    def speech_tracks(self, recipe: dict, n: int) -> list:
        """The talker, as one dry track per take. A scene may give several takes at different times
        and distances - someone breaking off mid-call and shouting is not one flat recording."""
        takes = recipe["speech"].get("segments") or [recipe["speech"]]
        tracks = []
        for take in takes:
            track = np.zeros(n)
            audio = sf.read(self.root / take["asset"], dtype="float64")[0] * 10 ** (take.get("gain_db", 0.0) / 20)
            place(track, audio, samples(take["onset_s"], self.fs))
            tracks.append(track)
        return tracks

    def limited(self, placed: list, srcs: list, speech: np.ndarray, bed: np.ndarray, recipe: dict) -> list:
        """A recording device's limiter: no event or other voice ends up more than
        `event_ceiling_db` (or the source's own `ceiling_db`) above the user at the microphone. A
        source with `floor_db` - a public-address announcement, made to be heard over everything -
        is brought up to at least that far above the user.

        Physically a smoke alarm a metre away is some 30 dB louder than someone talking to a phone,
        and a fixed-gain recording of it would leave the request inaudible after anti-clipping. A
        phone rides its gain down on a transient, and this does the same, one source at a time. It
        runs on the mic-side level, after the room, because that is the only place the level the
        listener hears is known; the recipe's level_db stays the source level before it.
        """
        fs, highpass = self.fs, self.cfg["acoustics"]["mic_highpass_hz"]
        speech_power = active_power(speech, fs)
        noise_gain2 = speech_power / np.mean(bed**2) / 10 ** (recipe["snr_db"] / 10)   # what mix() will apply
        out = []
        for w, s in zip(placed, srcs):
            if s["role"] in ("event", "voice") and np.any(w):
                # Measured at the level mix() will give it: P.56 has absolute thresholds, so a layer
                # still in SPL units (thousands) would be measured on the wrong part of its envelope.
                level = event_level(acoustics.mic_response(w, fs, highpass) * np.sqrt(noise_gain2), fs)
                ceiling = speech_power * 10 ** (s.get("ceiling_db", recipe["event_ceiling_db"]) / 10)
                if level > ceiling:
                    w = w * np.sqrt(ceiling / level)
                elif "floor_db" in s and level > 0 and level < speech_power * 10 ** (s["floor_db"] / 10):
                    w = w * np.sqrt(speech_power * 10 ** (s["floor_db"] / 10) / level)
                # Another person has to be heard over the room (a friend answering on a loud street raises
                # their voice): at least `voice_floor_over_bed_db` over the bed, even past the ceiling.
                over_bed = recipe.get("voice_floor_over_bed_db")
                if s["role"] == "voice" and over_bed is not None:
                    level = event_level(acoustics.mic_response(w, fs, highpass) * np.sqrt(noise_gain2), fs)
                    floor = speech_power * 10 ** ((over_bed - recipe["snr_db"]) / 10)   # the bed after mix()
                    if 0 < level < floor:
                        w = w * np.sqrt(floor / level)
            out.append(w)
        return out

    def render(self, recipe: dict):
        fs, env = self.fs, recipe["environment"]
        n = samples(recipe["duration_s"], fs)

        takes = recipe["speech"].get("segments") or [recipe["speech"]]
        srcs = recipe["sources"]
        tracks = self.speech_tracks(recipe, n) + [self.dry_signal(s, n) for s in srcs]
        wet = self.spatialize(tracks, [t["position"] for t in takes] + [s["position"] for s in srcs],
                              [[0.0, 0.0, 0.0]] * len(takes) + [s["velocity"] for s in srcs], env,
                              [False] * len(takes) + [s.get("diffuse", False) for s in srcs])

        placed = wet[len(takes):]

        def at_mic(role: str) -> np.ndarray:
            layer = sum((w for w, s in zip(placed, srcs) if s["role"] == role), np.zeros(n))
            return acoustics.mic_response(layer, fs, self.cfg["acoustics"]["mic_highpass_hz"])

        # The user's stem is everything the user utters: the takes, plus any non-verbal sound of
        # theirs that came from a recording (a sigh), placed where they stand.
        speech = (acoustics.mic_response(sum(wet[:len(takes)]), fs, self.cfg["acoustics"]["mic_highpass_hz"])
                  + at_mic("user_sound"))
        if "walk" in recipe["speech"]:
            speech = acoustics.walking_mic(speech, fs, recipe["speech"]["walk"])
        speech *= np.sqrt(10 ** (self.cfg["mix"]["speech_level_dbfs"] / 10) / active_power(speech, fs))
        if recipe.get("agc_db"):
            # The SNR was capped (a phone's gain control lifts a quiet room's floor), but the talker is
            # still that much nearer the mic than anyone else: events and other voices keep their
            # physical level relative to the user, not to the lifted floor.
            k = 10 ** (-recipe["agc_db"] / 20)
            placed = [w * k if s["role"] in ("event", "voice") else w for w, s in zip(placed, srcs)]
        bed = at_mic("bed")
        if recipe.get("event_ceiling_db") is not None:
            placed = self.limited(placed, srcs, speech, bed, recipe)
        events, others = at_mic("event"), at_mic("voice")
        # SNR is speech vs background; events and other people keep their physical level relative
        # to the background. Other people's voices are part of the noise stem, and also kept on
        # their own as `others` so the talkers can be told apart.
        noise = bed + events + others
        mixture, speech, noise_out = mix(speech, noise, recipe["snr_db"], fs, self.cfg["mix"]["ceiling"], reference=bed,
                                         watch=[others])
        gain = np.dot(noise_out, noise) / np.dot(noise, noise)  # the single scalar mix() applied to the noise
        bed, others = bed * gain, others * gain
        # `others` is written too, and a talker can peak above the noise stem where the bed or an
        # event cancels it; mix() never saw it, so the same anti-clipping is applied here.
        peak, ceiling = np.max(np.abs(others)), self.cfg["mix"]["ceiling"]
        if peak > ceiling:
            k = ceiling / peak
            speech, noise_out, bed, others = speech * k, noise_out * k, bed * k, others * k
            mixture = speech + noise_out
        if recipe.get("fade_out_s"):
            # A sample that stops the moment the talker does would cut the street off mid-rumble;
            # the same short ramp on both stems keeps mixture == speech + noise exact.
            ramp = np.ones(n)
            k = min(samples(recipe["fade_out_s"], fs), n)
            ramp[n - k:] = np.cos(0.5 * np.pi * np.arange(1, k + 1) / k)
            speech, noise_out, bed, others = speech * ramp, noise_out * ramp, bed * ramp, others * ramp
            mixture = speech + noise_out
        return mixture, speech, noise_out, bed, others


def quantize(speech: np.ndarray, noise: np.ndarray, others: np.ndarray = None) -> dict:
    """Single PCM16 quantization: stems are rounded, the mixture is their integer sum.

    `others` is a part of `noise`, not a third term of the mixture: it is written for reference.
    """
    speech_q = np.round(speech * PCM16_MAX).astype(np.int32)
    noise_q = np.round(noise * PCM16_MAX).astype(np.int32)
    stems = {"mixture": speech_q + noise_q, "speech": speech_q, "noise": noise_q}
    if others is not None:
        stems["others"] = np.round(others * PCM16_MAX).astype(np.int32)
    for name, x in stems.items():
        if np.max(np.abs(x)) > PCM16_MAX:  # astype(int16) would wrap around silently
            raise ValueError(f"{name} exceeds PCM16 range")
    return {name: x.astype(np.int16) for name, x in stems.items()}


def stem_file(out_dir: Path, stem: str, recipe: dict) -> Path:
    """`group` is set for sets filed one folder per case, like the 50-scenario catalogue."""
    return out_dir / stem / recipe.get("group", "") / f"{recipe['uid']}.wav"


def write_stems(out_dir: Path, recipe: dict, stems: dict, fs: int) -> None:
    for name, x in stems.items():
        if x.ndim != 1:
            raise ValueError(f"{recipe['uid']} {name}: every stem is mono, got shape {x.shape}")
        path = stem_file(out_dir, name, recipe)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, x, fs, subtype="PCM_16")


def manifest_row(recipe: dict) -> dict:
    env = recipe["environment"]
    mic = np.asarray(env["mic_m"])
    events = [s for s in recipe["sources"] if s["role"] == "event"]
    takes = recipe["speech"].get("segments") or [recipe["speech"]]
    return {"uid": recipe["uid"], "case": recipe["case"], "environment": env["type"],
            "speech_asset": ";".join(t["asset"] for t in takes),
            "rt60_s": env.get("rt60_s"), "snr_db": recipe["snr_db"], "agc_db": recipe.get("agc_db"),
            "device": env.get("mic_on", "held"), "furniture": ";".join(b["name"] for b in env.get("furniture") or []),
            "mouth_distance_m": round(float(np.mean([np.linalg.norm(np.asarray(t["position"]) - mic)
                                                     for t in takes])), 3),
            "bed_classes": ";".join(s["class"] for s in recipe["sources"] if s["role"] == "bed"),
            "event_classes": ";".join(s["class"] for s in events), "has_event": bool(events),
            **{f"{stem}_path": f"{stem}/{recipe['uid']}.wav" for stem in ("mixture", "speech", "noise")}}



def describe(recipe: dict) -> str:
    """One line per sample: what is in it and how close, which is what a listening pass wants to know."""
    mic = np.asarray(recipe["environment"]["mic_m"])
    times = np.arange(0.0, recipe["duration_s"], 0.05)
    parts = []
    for s in recipe["sources"]:
        if s["role"] == "bed":
            continue
        name = "voice" if s["role"] == "voice" else s["class"]
        track = np.asarray(s["position"]) + np.outer(times, s["velocity"])
        d = np.linalg.norm(track - mic, axis=1)
        through = {"transmission": "|wall", "loudspeaker": "|PA"}
        tag = "".join(v for k, v in through.items() if k in s)
        if np.any(s["velocity"]):
            parts.append(f"{name}@{d[int(s['onset_s'] / 0.05)]:.0f}m->{d.min():.0f}m passing")
        else:
            parts.append(f"{name}@{d[0]:.0f}m{tag}")
    beds = [s["class"] for s in recipe["sources"] if s["role"] == "bed"]
    return f"bed={beds} events={parts or 'none'}"


def asset_table(path: Path) -> dict:
    """{asset path: {duration_s, pauses}} from the speech manifest - all the sampler knows about speech."""
    df = pd.read_csv(path)
    return {r.asset: {"duration_s": r.duration_s, "speech_start_s": r.speech_start_s,
                      "speech_end_s": r.speech_end_s, "pauses": json.loads(r.pauses)}
            for r in df.itertuples()}


def prefer_clean(manifest: pd.DataFrame) -> pd.DataFrame:
    """clean_material first: it was cut and checked by hand. A class that has clean clips uses only those;
    the downloaded, uncut stores fill in for classes clean_material has none of."""
    clean = manifest.batch == "clean_material"
    classes_with_clean = set(manifest[clean]["class"])
    return manifest[clean | ~manifest["class"].isin(classes_with_clean)]


def clip_table(manifest: pd.DataFrame) -> dict:
    """{class: {uid: {dur_s, active_share, spans}}} - everything the sampler is allowed to know about the audio.
    `spans` are the stretches where the recording sounds (vrda.cache); [] when the manifest predates them."""
    manifest = prefer_clean(manifest)
    spans = manifest["active_spans"] if "active_spans" in manifest else pd.Series([None] * len(manifest), index=manifest.index)
    return {c: {r.uid: {"dur_s": r.duration_on_disk, "active_share": r.active_share, "batch": r.batch,
                        "spans": json.loads(spans[i]) if isinstance(spans[i], str) else []}
                for i, r in zip(g.index, g.itertuples())} for c, g in manifest.groupby("class")}


def load_pool(cfg: dict, root: Path) -> dict:
    """All cached event clips in RAM (~200 MB), so rendering never touches the disk per sample."""
    manifest = pd.read_parquet(root / cfg["paths"]["manifest"])
    cache_dir = root / cfg["paths"]["cache_dir"]
    return {uid: sf.read(cache_dir / c / f"{uid}.flac", dtype="float64")[0]
            for c, uid in sorted(zip(manifest["class"], manifest.uid))}


_TASK = {}


def _run_task(item):
    return _TASK["fn"](item)


def fan_out(fn, items, workers: int):
    """fn over items, results in input order. With workers > 1 the items go to forked processes,
    which inherit fn and what it holds (the clip pool) instead of loading it again. Every sample is
    rendered from its own recipe alone, so the output does not depend on the number of workers."""
    if workers <= 1:
        yield from map(fn, items)
        return
    _TASK["fn"] = fn
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        yield from pool.imap(_run_task, items, chunksize=2)


def load_scene(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def scripted_recipes(cfg: dict, paths: dict, clips: dict, assets: dict, seeds: int):
    """Scenes written out by hand in conf/scene/v2, on their own timeline."""
    for case_path in sorted((paths["scene_dir"] / "v2").glob("*.yaml")):
        case = load_scene(case_path)
        for k in range(seeds):
            yield sample_recipe(f"{case['name']}-{k:03d}", case, cfg, clips, assets)


def catalogue_recipes(cfg: dict, paths: dict, clips: dict, assets: dict):
    """The 50 outdoor scenarios, ten variants each, written by tools/build_scenes_v3.py.

    The variants of one scenario share its place and its beds; what differs is the recording of the
    incident, how near and how late it happens, the emotional register and the words.
    """
    for case_path in sorted((paths["scene_dir"] / "v3").glob("*.yaml")):
        case = load_scene(case_path)
        shared = {k: v for k, v in case.items() if k != "variants"}
        for variant in case["variants"]:
            recipe = sample_recipe(f"{case['name']}_{variant['id']}", {**shared, **variant},
                                   cfg, clips, assets)
            yield {**recipe, "group": case["name"], "register": variant["register"]}


def bench_recipes(cfg: dict, paths: dict, clips: dict, assets: dict):
    """The assistant benchmark, written by tools/build_bench.py: one scene file per scenario of
    aac_bench_scenarios.jsonl, each variant its own room, voices and request.

    Samples are filed by place (in_house, public_indoor, ...) rather than by scenario - a few large
    folders are easier to go through than 168 small ones, and the file name carries the scenario.
    """
    for case_path in sorted((paths["scene_dir"] / "bench").glob("*.yaml")):
        case = load_scene(case_path)
        shared = {k: v for k, v in case.items() if k != "variants"}
        for variant in case["variants"]:
            recipe = sample_recipe(variant["uid"], {**shared, **variant}, cfg, clips, assets)
            yield {**recipe, "group": variant["folder"], "bench": variant["bench"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    parser.add_argument("--set", choices=SETS, default="bench",
                        help="bench: the assistant benchmark; catalogue: the 50 outdoor scenarios; "
                             "scripted: the hand-written scene")
    parser.add_argument("--seeds", type=int, default=1, help="samples per hand-written scene")
    parser.add_argument("--only", nargs="*", help="render just these sample ids (a pilot)")
    parser.add_argument("--recipes", help="render exactly these recipes (a published recipes.jsonl) "
                                          "instead of drawing them from the scene files")
    parser.add_argument("--workers", type=int, default=1, help="samples rendered in parallel (processes)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    paths = {k: root / v for k, v in cfg["paths"].items()}
    manifest = pd.read_parquet(paths["manifest"])
    clips = clip_table(manifest)
    assets = asset_table(paths["speech_table"])
    renderer = Renderer(cfg, root, load_pool(cfg, root))

    audio_dir = paths[OUT_DIR[args.set]]
    # Read before the output folder is cleared: a published recipes.jsonl usually lives in it.
    published = ([json.loads(line) for line in Path(args.recipes).read_text(encoding="utf-8").splitlines() if line.strip()]
                 if args.recipes else None)
    for stem in ("mixture", "speech", "noise", "others"):
        shutil.rmtree(audio_dir / stem, ignore_errors=True)  # drop stale files from a larger previous run
        (audio_dir / stem).mkdir(parents=True)
    recipes = []
    recipes_of = {"bench": lambda: bench_recipes(cfg, paths, clips, assets),
                  "catalogue": lambda: catalogue_recipes(cfg, paths, clips, assets),
                  "scripted": lambda: scripted_recipes(cfg, paths, clips, assets, args.seeds)}
    def render_one(recipe: dict) -> dict:
        _, speech, noise, _, others = renderer.render(recipe)
        stems = quantize(speech, noise, others if args.set == "bench" else None)
        write_stems(audio_dir, recipe, stems, cfg["sample_rate"])
        return recipe

    todo = (r for r in (published if published is not None else recipes_of[args.set]())
            if not args.only or r["uid"] in args.only)
    for recipe in fan_out(render_one, todo, args.workers):
        recipes.append(recipe)
        print(f"{recipe['uid']:28s} snr={recipe['snr_db']:5.1f}dB {describe(recipe)}", flush=True)

    with open(audio_dir / "recipes.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recipes)
    pd.DataFrame([manifest_row(r) for r in recipes]).to_csv(audio_dir / "manifest.csv", index=False)


if __name__ == "__main__":
    main()

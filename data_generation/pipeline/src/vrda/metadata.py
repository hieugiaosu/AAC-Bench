"""Per-sample metadata for a rendered set: <out_dir>/metadata.jsonl, one object per sample.

Everything a reader needs without opening the pipeline: which scenario row the sample came from, the
spoken text and who spoke it, every sound in it with its licence, the levels measured on the files,
and the checksum of each stem. Built from what other steps already wrote - recipes.jsonl, manifests/,
reports/*_samples.csv - so nothing here re-renders or re-measures audio.

It carries no file paths. The audio for a sample is <stem>/<sample_id>.wav, and a path from this
machine means nothing to whoever opens the folder next. What a reader cannot reconstruct - the scene
files, the recipes - stays in recipes.jsonl next to it.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from vrda.render import OUT_DIR, SETS, stem_file

SCHEMA = "vrda-sample-v4"
STEMS = ("mixture", "speech", "noise")


def speech_catalogue(root: Path, config_paths: list, provenance: dict) -> dict:
    """{asset path: {text, speaker, licences}} from the speech configs that produced the assets.

    A synthetic take has two licences behind it - the engine that spoke it and the model whose
    built-in voice it is - and both are recorded, the same way a recording carries its own.
    """
    engine, voice_model = provenance["engine"], provenance["voice_model"]
    catalogue = {}
    for name in config_paths:
        with open(root / name, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for key, utt in cfg["utterances"].items():
            text, voice = utt["text"], utt["voice"]
            catalogue[f"{cfg['out_dir']}/{key}.wav"] = {
                "text": " ... ".join(text) if isinstance(text, list) else text,
                "speaker": voice,
                **{k: utt[k] for k in ("style", "emotion", "intensity") if k in utt},
                "engine": f"{engine['name']} {engine['version']}",
                "engine_license_spdx": engine["license_spdx"], "engine_source_url": engine["source_url"],
                "voice_model": voice_model["name"], "voice": voice,
                "voice_license_spdx": voice_model["license_spdx"], "voice_source_url": voice_model["source_url"],
            }
    return catalogue


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clip_facts(uid: str, materials: pd.DataFrame, speech: dict, batch: str) -> dict:
    """Where one sound came from: licence and source for a recording, text and voice for a generated one.

    `new_material` marks the clips downloaded for this batch (continuous traffic, open-air ambience),
    as opposed to the curated clean_material store the earlier sets were built from.
    """
    if uid in speech:
        return {"origin": "generated_speech", "batch": batch, **speech[uid]}
    row = materials.loc[uid]
    return {"origin": "recording", "clip_id": uid, "batch": row.batch, "title": row.title,
            "uploader": row.uploader,
            "license_spdx": row.license_spdx, "license_url": row.license_url,
            "attribution_required": bool(row.attribution_required), "source_url": row.source_url,
            "clip_duration_s": round(float(row.duration_on_disk), 3),
            "new_material": bool(str(row.path).startswith("extra_material"))}


def source_entry(src: dict, mic: np.ndarray, duration: float, materials: pd.DataFrame, speech: dict) -> dict:
    """One bed or event as it was rendered, including how far away it was and whether it moved."""
    position, velocity = np.asarray(src["position"]), np.asarray(src["velocity"])
    entry = {"role": src["role"], "kind": src["kind"], "class": src["class"],
             "level_db_at_1m": src["level_db"],
             "distance_m": round(float(np.linalg.norm(position - mic)), 2)}
    if np.any(velocity):
        times = np.arange(0.0, duration, 0.05)
        track = np.linalg.norm(position + np.outer(times, velocity) - mic, axis=1)
        entry["motion"] = {"speed_kmh": round(float(np.linalg.norm(velocity) * 3.6), 1),
                           "closest_approach_m": round(float(track.min()), 2),
                           "closest_approach_s": round(float(times[track.argmin()]), 2)}
    if src["kind"] == "loop":
        entry["segments"] = [{"onset_s": s["onset_s"], "dur_s": s["dur_s"],
                              **clip_facts(s["uid"], materials, speech, s["batch"])}
                             for s in src["segments"]]
    else:
        entry.update({"onset_s": src["onset_s"], "dur_s": src["dur_s"],
                      **clip_facts(src["uid"], materials, speech, src["batch"])})
    return entry


def speech_entry(sp: dict, mic: np.ndarray, catalogue: dict) -> dict:
    """The talker. A scripted scene has several takes on a timeline; the rest have one."""
    def take(t: dict) -> dict:
        return {"onset_s": t["onset_s"], "gain_db": t.get("gain_db", 0.0),
                "mouth_distance_m": round(float(np.linalg.norm(np.asarray(t["position"]) - mic)), 3),
                **catalogue.get(t["asset"], {})}

    if "segments" not in sp:
        return {"language": "en", **take(sp)}
    entry = {"language": "en", "takes": [take(t) for t in sp["segments"]]}
    if "walk" in sp:
        entry["carried_mic"] = {**sp["walk"],
                                "note": "level and top end move with the stride of whoever holds the phone"}
    return entry


def sample_entry(recipe: dict, out_dir: Path, cfg: dict, scenario: dict, measured: dict,
                 materials: pd.DataFrame, speech: dict) -> dict:
    mic = np.asarray(recipe["environment"]["mic_m"])
    sp = recipe["speech"]
    info = sf.info(str(stem_file(out_dir, "mixture", recipe)))
    sources = [source_entry(s, mic, recipe["duration_s"], materials, speech) for s in recipe["sources"]]
    clips = [c for s in sources for c in (s.get("segments") or [s])]
    env = recipe["environment"]
    entry = {
        "schema_version": SCHEMA,
        "sample_id": recipe["uid"],               # the audio is <stem>/<sample_id>.wav
        "scene": recipe["case"],
        "uses": {
            "revision": cfg["revision"],          # the run that produced this sample
            "scenario_set": bool(scenario),       # from a scenario table, not a one-off hand-written scene
            "new_material": any(c.get("new_material") for c in clips),
            "new_material_ids": sorted({c["clip_id"] for c in clips if c.get("new_material")}),
            "material_batches": sorted({c["batch"] for c in clips}),
            "generated_background_speech": any(c.get("origin") == "generated_speech" for c in clips),
        },
        "audio": {"frames": info.frames,   # exact length; duration_s is this rounded, for reading
                  "duration_s": round(info.duration, 4), "sample_rate": info.samplerate,
                  "channels": info.channels, "encoding": "PCM_16",
                  "relation": "mixture == speech + noise, sample for sample",
                  "sha256": {stem: sha256(stem_file(out_dir, stem, recipe))
                             for stem in STEMS + ("others",) if stem_file(out_dir, stem, recipe).exists()}},
        "acoustics": {"environment": env["type"], "master_seed": recipe["master_seed"],
                      "ambient_db_spl": recipe.get("ambient_db_spl"),
                      **({"room_m": env["dims_m"], "rt60_s": env["rt60_s"]} if env["type"] == "indoor" else
                         {"reflectors": len(env["planes"])})},
        "snr": {"target_db": recipe["snr_db"], "measured_db": measured["snr_measured_db"],
                "definition": "P.56 active speech level against the continuous background only",
                "derivation": ("from the setting's ambient level: conversational effort plus the Lombard "
                               "rise, minus the distance to the phone") if recipe.get("ambient_db_spl")
                              else "range given in the scene file"},
        "speech": speech_entry(sp, mic, speech),
        "sources": sources,
        "measured": {k: v for k, v in measured.items() if k != "snr_measured_db"},
    }
    if scenario:
        entry["scenario"] = scenario
    return entry


def measurements(path: Path) -> dict:
    """Per-sample QC numbers, measured on the written files by `make qc`."""
    df = pd.read_csv(path)
    out = {}
    for row in df.itertuples():
        out[row.uid] = {"snr_measured_db": round(row.snr_measured_db, 3),
                        "event_to_speech_db": None if pd.isna(row.event_to_speech_db) else round(row.event_to_speech_db, 2),
                        "speech_dbfs": round(row.speech_dbfs, 2), "bed_dbfs": round(row.bed_dbfs, 2),
                        "event_to_bed_db": None if pd.isna(row.event_to_bed_db) else round(row.event_to_bed_db, 2),
                        "clip_ratio": row.clip_ratio, "additivity_max_err": row.additivity_max_err,
                        "has_event": bool(row.has_event)}
    return out


def flat_row(entry: dict) -> dict:
    """One row per sample for filtering and joining; metadata.jsonl stays the full record."""
    scenario, events = entry.get("scenario", {}), [s for s in entry["sources"] if s["role"] == "event"]
    # Columns that only mean something for one set are only written for that set.
    if "labels" in scenario:
        per_set = {"bench_id": scenario["id"], "section": scenario["section"], "place": scenario["place"],
                   "place_detail": scenario["place_detail"], "room": scenario["room"],
                   "variant": scenario["variant"], "split": scenario.get("split"),
                   "pair_group": scenario.get("pair_group"),
                   "user_request": scenario["user_request"]["text"],
                   "request_emotion": scenario["user_request"].get("emotion"),
                   "user_voice": scenario["user_request"]["voice"],
                   **{f"label_{k}": v for k, v in scenario["labels"].items()},
                   "description": scenario.get("description")}
    elif "cue" in scenario:
        per_set = {k: scenario.get(k) for k in ("setting", "activity", "cue", "consequence", "variant", "register")}
    else:
        per_set = {}
    single_take = ({} if "takes" in entry["speech"] else
                   {"speaker": entry["speech"].get("speaker"), "speech_text": entry["speech"].get("text")})
    return {
        "sample_id": entry["sample_id"], "scene": entry["scene"], "revision": entry["uses"]["revision"],
        **per_set,
        "environment": entry["acoustics"]["environment"], "duration_s": entry["audio"]["duration_s"],
        "from_scenario_set": entry["uses"]["scenario_set"],
        "uses_new_material": entry["uses"]["new_material"],
        "new_material_count": len(entry["uses"]["new_material_ids"]),
        "ambient_db_spl": entry["acoustics"]["ambient_db_spl"],
        "snr_db_target": entry["snr"]["target_db"], "snr_db_measured": entry["snr"]["measured_db"],
        "speech_dbfs": entry["measured"]["speech_dbfs"], "bed_dbfs": entry["measured"]["bed_dbfs"],
        "event_to_bed_db": entry["measured"]["event_to_bed_db"],
        "event_to_speech_db": entry["measured"]["event_to_speech_db"],
        "bed_classes": ";".join(s["class"] for s in entry["sources"] if s["role"] == "bed"),
        "event_classes": ";".join(s["class"] for s in events),
        "other_voices": sum(1 for s in entry["sources"] if s["role"] == "voice"),
        "event_onsets_s": ";".join(str((s.get("segments") or [s])[0]["onset_s"]) for s in events),
        **single_take,
        "mixture_sha256": entry["audio"]["sha256"]["mixture"],
    }


def catalogue_blocks(path: Path) -> dict:
    """{scenario id: what the scenario is about}, read back from the outdoor catalogue.

    This is the part of a sample that is not audible in one clip: what the talker was busy with,
    which sound was the warning they talked through, and which one was the consequence.
    """
    cat = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {s["id"]: {"scenario_id": s["id"], "title": s["title"], "setting": s["setting"],
                      "activity": s["activity"], "cue": s["cue"], "consequence": s["consequence"],
                      "structure": "cue during speech, talker does not react, consequence follows"}
            for s in cat["scenarios"]}


def write_licenses(entries: list, path: Path, provenance: dict) -> None:
    """Every licence the set depends on, in one file that travels with the audio.

    Recordings are listed once each with the attribution their licence asks for; the generated
    voices name the engine and the voice model. Built from the metadata itself, so it covers
    exactly the clips these samples use - no more, no less.
    """
    clips = {}
    for entry in entries:
        for src in entry["sources"]:
            for part in src.get("segments") or [src]:
                if part.get("origin") == "recording":
                    clips[part["clip_id"]] = part
    engine, voice = provenance["engine"], provenance["voice_model"]
    lines = ["# Licences", "",
             f"{len(entries)} samples. Every sound in them is either a recording under an open licence",
             "(listed below, with the attribution each licence asks for) or speech generated with open models.", "",
             "## Generated speech", "",
             f"- Engine: {engine['name']} {engine['version']} - {engine['license_spdx']} - {engine['source_url']}",
             f"- Voices: {voice['name']} (built-in speakers) - {voice['license_spdx']} - {voice['source_url']}", "",
             f"## Recordings ({len(clips)})", "",
             "| Clip | Title | Author | Licence | Source |", "|---|---|---|---|---|"]
    for uid, c in sorted(clips.items()):
        title = str(c["title"]).replace("|", "/")
        lines.append(f"| {uid} | {title} | {c['uploader']} | [{c['license_spdx']}]({c['license_url']}) | {c['source_url']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    parser.add_argument("--set", choices=SETS, default="bench")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    catalogue = args.set == "catalogue"
    out_dir = root / cfg["paths"][OUT_DIR[args.set]]
    qc_report = cfg["paths"]["qc_report"] + f"_{args.set}"

    materials = pd.read_parquet(root / cfg["paths"]["manifest"]).set_index("uid")
    speech = speech_catalogue(root, sorted(str(p.relative_to(root)) for p in (root / "conf").glob("speech*.yaml")
                                          if "refs" not in p.name), cfg["speech_provenance"])
    measured = measurements(root / f"{qc_report}_samples.csv")
    scenarios = catalogue_blocks(root / "conf/scenarios/catalogue.yaml") if catalogue else {}

    entries = []
    with open(out_dir / "recipes.jsonl", encoding="utf-8") as f:
        for line in f:
            recipe = json.loads(line)
            scenario = (recipe["bench"] if args.set == "bench" else
                        {**scenarios[recipe["case"]], "variant": recipe["uid"].rsplit("_", 1)[1],
                         "register": recipe.get("register")} if catalogue else {})
            entries.append(sample_entry(recipe, out_dir, cfg, scenario, measured[recipe["uid"]],
                                        materials, speech))

    with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    pd.DataFrame([flat_row(e) for e in entries]).to_csv(out_dir / "index.csv", index=False)
    write_licenses(entries, out_dir / "LICENSES.md", cfg["speech_provenance"])
    print(f"metadata: {len(entries)} samples -> {out_dir / 'metadata.jsonl'}, index.csv, LICENSES.md")


if __name__ == "__main__":
    main()

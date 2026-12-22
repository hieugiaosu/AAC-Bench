"""Build materials.parquet, excluded.csv, class_stats.csv and ATTRIBUTIONS.md from the material stores.

clean_material/ field authority: decision <- _decisions.json, label <- _labels.json overrides,
license/attribution/freesound_id <- <class>/cut_metadata.json.

extra_material/ holds clips downloaded for sounds clean_material has no class for (continuous traffic,
open-air ambience); its licenses.json carries the same fields in one flat list.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_trim(uid: str, trim, duration: float, tol: float) -> None:
    """Files on disk must already be cut; applying the trim again would chop event onsets."""
    if trim is not None and abs(duration - (trim[1] - trim[0])) > tol:
        raise ValueError(f"{uid}: disk duration {duration:.3f}s != trim span {trim}; file may be uncut")


def build_rows(material_dir: Path, cfg: dict):
    decisions = load_json(material_dir / "_decisions.json")
    overrides = load_json(material_dir / "_labels.json")["overrides"]
    trims = load_json(material_dir / "_trims.json")
    allowed = set(cfg["license"]["allowed_spdx"])
    tol = cfg["index"]["trim_tolerance_sec"]

    kept, excluded = [], []
    for meta_path in sorted(material_dir.glob("*/cut_metadata.json")):
        for clip in load_json(meta_path)["clips"]:
            uid, lic, src = clip["clip_id"], clip["license"], clip["source"]
            label = overrides.get(uid, clip["label"])
            reason = ("not_keep" if decisions.get(uid) != "keep"
                      else "license_none" if lic["spdx"] is None
                      else "license_not_allowed" if lic["spdx"] not in allowed
                      else None)
            if reason:
                excluded.append({"uid": uid, "class": label, "reason": reason,
                                 "freesound_id": src.get("freesound_id")})
                continue

            path = material_dir.parent / clip["output_file"]
            info = sf.info(str(path))
            trim = trims.get(uid)
            check_trim(uid, trim, info.duration, tol)
            kept.append({
                "uid": uid, "class": label, "path": clip["output_file"],
                "freesound_id": src.get("freesound_id"), "batch": "clean_material",
                "duration_on_disk": info.duration, "sample_rate": info.samplerate,
                "channels": info.channels,
                "trim_start": trim[0] if trim else None, "trim_end": trim[1] if trim else None,
                "trim_applied": False,  # verified already cut on disk
                "license_spdx": lic["spdx"], "license_url": lic["url"],
                "attribution_required": lic["attribution_required"],
                "title": src.get("title"), "uploader": src.get("uploader"),
                "source_url": src.get("freesound_url"),
            })

    # Rejected clips never reach cut_metadata.json; log them so class counts are explainable.
    for uid, decision in sorted(decisions.items()):
        if decision != "keep":
            excluded.append({"uid": uid, "class": overrides.get(uid), "reason": "rejected",
                             "freesound_id": None if uid.startswith("dc:") else uid})
    return kept, excluded


def extra_rows(extra_dir: Path, cfg: dict) -> tuple:
    """Rows for the downloaded clips. Same columns as clean_material, licensed per clip in licenses.json."""
    if not (extra_dir / "licenses.json").exists():
        return [], []
    allowed = set(cfg["license"]["allowed_spdx"])
    kept, excluded = [], []
    for clip in load_json(extra_dir / "licenses.json")["clips"]:
        if clip["license_spdx"] not in allowed:
            excluded.append({"uid": clip["uid"], "class": clip["class"], "reason": "license_not_allowed",
                             "freesound_id": None})
            continue
        info = sf.info(str(extra_dir.parent / clip["path"]))
        kept.append({
            "uid": clip["uid"], "class": clip["class"], "path": clip["path"], "freesound_id": None,
            "batch": clip.get("added", "extra_material"),   # which round of downloads it arrived in
            "duration_on_disk": info.duration, "sample_rate": info.samplerate, "channels": info.channels,
            "trim_start": None, "trim_end": None, "trim_applied": False,
            "license_spdx": clip["license_spdx"], "license_url": clip["license_url"],
            "attribution_required": clip["attribution_required"], "title": clip["title"],
            "uploader": clip["uploader"], "source_url": clip["source_url"],
        })
    return kept, excluded


def class_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Counted by source recording, not by file: clips cut from one Freesound upload are one sound."""
    df = df.assign(source_key=df.freesound_id.fillna(df.uid))
    stats = df.groupby("class").agg(n_files_keep=("uid", "size"),
                                    n_sources=("source_key", "nunique"),
                                    total_sec=("duration_on_disk", "sum"))
    return stats.sort_values(["n_sources", "total_sec"], ascending=False).round({"total_sec": 1})


def write_attributions(df: pd.DataFrame, path: Path) -> None:
    lines = ["# Attributions", "",
             "Sound events and backgrounds: FSD50K (eval split, CC BY 4.0) / Freesound, plus a few clips",
             "from Wikimedia Commons for continuous traffic and open-air ambience; per-clip licenses below.",
             "Speech: Qwen3-TTS-12Hz-1.7B-CustomVoice (Apache-2.0) built-in voices, see `assets/speech/en/SOURCE.md`.",
             "Room simulation: pyroomacoustics (MIT).", "",
             "| uid | class | title | uploader | license | source |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.uid} | {r['class']} | {r.title} | {r.uploader} | {r.license_spdx} | {r.source_url} |"
              for _, r in df.iterrows()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    paths = {k: root / v for k, v in cfg["paths"].items()}

    kept, excluded = build_rows(paths["material_dir"], cfg)
    extra_kept, extra_excluded = extra_rows(paths["extra_material"], cfg)
    kept, excluded = kept + extra_kept, excluded + extra_excluded
    # Recordings rejected by ear in the review UI (tools/apply_review.py): out of every pool, beds included.
    blocklist_path = root / "conf/bench/review/material_blocklist.yaml"
    blocked = set(((yaml.safe_load(blocklist_path.read_text(encoding="utf-8")) or {}).get("clips") or [])
                  if blocklist_path.exists() else ())
    excluded += [{"uid": r["uid"], "class": r["class"], "reason": "review_blocked", "freesound_id": r["freesound_id"]}
                 for r in kept if str(r["uid"]) in blocked]
    kept = [r for r in kept if str(r["uid"]) not in blocked]
    df = pd.DataFrame(kept).sort_values(["class", "uid"], ignore_index=True)
    stats = class_stats(df)

    for key in ("manifest", "excluded", "class_stats", "attributions"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths["manifest"], index=False)
    pd.DataFrame(excluded).to_csv(paths["excluded"], index=False)
    stats.to_csv(paths["class_stats"])
    write_attributions(df, paths["attributions"])

    print(stats.to_string())
    print(f"\nkept {len(df)} clips, {df.duration_on_disk.sum():.1f}s | excluded {len(excluded)}")


if __name__ == "__main__":
    main()

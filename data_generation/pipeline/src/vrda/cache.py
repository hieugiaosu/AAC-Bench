"""Decode every manifest clip to 16 kHz mono float and store it as FLAC under cache_dir/<class>/<uid>.flac.

Also writes `active_share` and `active_spans` back into the manifest: this is the step that has the
samples, and the sampler needs them without reading audio - a clip that is silent half the time makes a
poor event, and an uncut recording with one beep in 25 s has to be cut where the beep is.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import yaml


def to_16k_mono(audio: np.ndarray, sr: int, target_sr: int, quality: str) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio if sr == target_sr else soxr.resample(audio, sr, target_sr, quality=quality)


def active_share(x: np.ndarray, fs: int, window_s: float, floor_db: float) -> float:
    """Share of the clip whose short-time power is within `floor_db` of its loudest window."""
    win = int(round(window_s * fs))
    power = (x[:len(x) // win * win] ** 2).reshape(-1, win).mean(1)
    return float(np.mean(power >= power.max() * 10 ** (floor_db / 10)))


def active_spans(x: np.ndarray, fs: int, window_s: float, floor_db: float, merge_gap_s: float) -> list:
    """[[start, end, peak_db], ...] where the clip sounds (same test as active_share), peak_db = the span's
    loudest window against the clip's loudest (0 = the loudest part); gaps shorter than `merge_gap_s` are
    closed, so a beep-beep-beep pattern is one span."""
    win = int(round(window_s * fs))
    power = (x[:len(x) // win * win] ** 2).reshape(-1, win).mean(1)
    if not len(power) or power.max() <= 0:
        return []
    on = power >= power.max() * 10 ** (floor_db / 10)
    spans, start = [], None
    for i, flag in enumerate(np.append(on, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append([start * window_s, i * window_s])
            start = None
    merged = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < merge_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    peak = lambda a, b: 10 * np.log10(power[int(round(a / window_s)):int(round(b / window_s))].max() / power.max())
    return [[round(a, 3), round(b, 3), round(float(peak(a, b)), 1)] for a, b in merged]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    material_root = (root / cfg["paths"]["material_dir"]).parent
    cache_dir = root / cfg["paths"]["cache_dir"]
    manifest = pd.read_parquet(root / cfg["paths"]["manifest"])

    written, shares, spans = 0, {}, {}
    rows = manifest.sort_values(["class", "uid"])[["class", "uid", "path"]]
    for label, uid, path in rows.itertuples(index=False, name=None):
        out = cache_dir / label / f"{uid}.flac"
        if out.exists():
            audio = sf.read(out, dtype="float64")[0]
        else:
            audio, sr = sf.read(material_root / path, dtype="float64", always_2d=False)
            audio = to_16k_mono(audio, sr, cfg["sample_rate"], cfg["cache"]["resample_quality"])
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, audio, cfg["sample_rate"], subtype=cfg["cache"]["flac_subtype"])
            written += 1
        shares[uid] = active_share(audio, cfg["sample_rate"], cfg["cache"]["active_window_s"],
                                   cfg["cache"]["active_floor_db"])
        spans[uid] = json.dumps(active_spans(audio, cfg["sample_rate"], cfg["cache"]["active_window_s"],
                                             cfg["cache"]["active_floor_db"], cfg["cache"]["active_merge_gap_s"]))

    manifest["active_share"] = manifest.uid.map(shares).round(4)
    manifest["active_spans"] = manifest.uid.map(spans)
    manifest.to_parquet(root / cfg["paths"]["manifest"], index=False)
    print(f"cache: {written} written, {len(manifest) - written} already present -> {cache_dir}")


if __name__ == "__main__":
    main()

"""Speech assets -> manifests/speech.csv: duration, where the talking starts and stops, and the pauses.

The sampler may not read audio, but it has to know where a talker stops for breath to drop an event
into a gap rather than across a word. This step measures that once, from the committed assets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml


def pauses(x: np.ndarray, fs: int, window_s: float, floor_db: float, min_pause_s: float) -> list:
    """Stretches quieter than `floor_db` below the loudest window, lasting at least `min_pause_s`."""
    win = int(round(window_s * fs))
    power = (x[:len(x) // win * win] ** 2).reshape(-1, win).mean(1)
    quiet = np.flatnonzero(power < power.max() * 10 ** (floor_db / 10))
    if quiet.size == 0:
        return []
    runs = np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1)
    return [[round(r[0] * window_s, 3), round((r[-1] + 1) * window_s, 3)]
            for r in runs if len(r) * window_s >= min_pause_s]


def spoken_span(x: np.ndarray, fs: int, window_s: float, floor_db: float):
    """First and last moment anything is said. A take usually opens and closes with silence, and a
    sample trimmed to the file would keep that silence twice over."""
    win = int(round(window_s * fs))
    power = (x[:len(x) // win * win] ** 2).reshape(-1, win).mean(1)
    loud = np.flatnonzero(power >= power.max() * 10 ** (floor_db / 10))
    return round(float(loud[0] * window_s), 3), round(float((loud[-1] + 1) * window_s), 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    speech_cfg = cfg["speech_index"]

    rows = []
    for path in sorted((root / cfg["paths"]["speech_dir"]).rglob("*.wav")):
        if "_stale" in path.parts:      # takes no config asks for any more (gen_speech_qwen --prune)
            continue
        audio, fs = sf.read(path, dtype="float64")
        if fs != cfg["sample_rate"]:
            raise ValueError(f"{path} is {fs} Hz, expected {cfg['sample_rate']}")
        gaps = pauses(audio, fs, speech_cfg["window_s"], speech_cfg["floor_db"], speech_cfg["min_pause_s"])
        first, last = spoken_span(audio, fs, speech_cfg["window_s"], speech_cfg["floor_db"])
        rows.append({"asset": str(path.relative_to(root)), "duration_s": round(len(audio) / fs, 4),
                     "speech_start_s": first, "speech_end_s": last, "pauses": json.dumps(gaps)})
    out = root / cfg["paths"]["speech_table"]
    columns = ["asset", "duration_s", "speech_start_s", "speech_end_s", "pauses"]
    pd.DataFrame(rows, columns=columns).to_csv(out, index=False)   # header even with no assets yet
    print(f"speech: {len(rows)} assets -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Rebuild every clip from the published recipes, without TTS or a GPU: bit for bit on the release's platform; on
# other CPUs / library builds, floating-point differences can move a few samples by 1 LSB.
#   bash scripts/download_data.sh build     # once: recipes, the recordings and the speech takes
#   bash scripts/reproduce_audio.sh [--workers 8] [--only INI-02_v00 ADR-01_v00]
# Steps: index the recordings, decode them to 16 kHz, index the speech takes, render data/recipes.jsonl, run the
# checks, write the metadata. The clips land in data_generation/pipeline/out/bench/ and are compared with the sha256
# in data/metadata.jsonl (and, where that differs, with the downloaded clip, within 1 LSB).
# Needs the pipeline environment: pip install -r data_generation/pipeline/requirements.txt
set -eo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT/data_generation/pipeline"
PY=${PY:-python}
[ -f ../material/_decisions.json ] || { echo "no data_generation/material: bash scripts/download_data.sh build"; exit 1; }
[ -d assets/speech/en/bench/user ] || { echo "no speech takes: bash scripts/download_data.sh build"; exit 1; }
export PYTHONPATH=src
mkdir -p manifests reports .cache
$PY -m vrda.index --config conf/config.yaml
$PY -m vrda.cache --config conf/config.yaml
$PY -m vrda.speech_index --config conf/config.yaml
$PY -m vrda.render --config conf/config.yaml --set bench --recipes "$ROOT/data/recipes.jsonl" "$@"
for a in "$@"; do [ "$a" = --only ] && PARTIAL=1; done
if [ -z "$PARTIAL" ]; then
  $PY -m vrda.qc --config conf/config.yaml --set bench --workers 8
  $PY -m vrda.metadata --config conf/config.yaml --set bench
fi
$PY - "$ROOT/data/metadata.jsonl" out/bench <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
want = {}
for l in open(sys.argv[1], encoding="utf-8"):
    if l.strip():
        m = json.loads(l)
        want[m["sample_id"]] = m["audio"]["sha256"]
ref_root, out = Path(sys.argv[1]).parent, Path(sys.argv[2])
same, close, bad = 0, 0, []
for p in sorted(out.glob("*/*/*.wav")):
    stem, sid = p.parent.parent.name, p.stem
    if stem not in ("mixture", "speech", "noise") or sid not in want:     # others: not released
        continue
    if hashlib.sha256(p.read_bytes()).hexdigest() == want[sid][stem]:
        same += 1
        continue
    ref = ref_root / stem / p.parent.name / p.name          # the downloaded clip, if there is one
    if ref.exists():
        a, b = sf.read(p, dtype="int16")[0].astype(int), sf.read(ref, dtype="int16")[0].astype(int)
        if len(a) == len(b) and np.abs(a - b).max() <= 1:
            close += 1
            continue
    bad.append(f"{stem}/{sid}")
print(f"identical to the release: {same} files; within 1 LSB of the downloaded clip: {close}; different: {len(bad)}"
      + (f" (e.g. {bad[:5]}; a file not identical and without a downloaded copy counts as different)" if bad else ""))
sys.exit(1 if bad or not same + close else 0)
PYEOF

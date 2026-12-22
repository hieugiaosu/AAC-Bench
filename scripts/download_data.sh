#!/usr/bin/env bash
# Download AAC-Bench from Hugging Face (https://huggingface.co/datasets/ML4USpeech/AAC-Bench) into data/.
#   bash scripts/download_data.sh            # labels + metadata + all three stems (mixture, speech, noise), ~1.5 GB
#   bash scripts/download_data.sh mixture    # labels + metadata + the mixture only (conditions A, D, E', listening task)
#   bash scripts/download_data.sh text       # labels + metadata only (text conditions, scoring, human labels)
#   bash scripts/download_data.sh build      # + the recordings and speech takes to rebuild the audio (~1.7 GB),
#                                            #   unpacked into data_generation/ (then: bash scripts/reproduce_audio.sh)
# Needs huggingface_hub (pip install huggingface_hub). Interrupted downloads resume.
set -eo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT"
REPO=${REPO:-ML4USpeech/AAC-Bench}
PY=${PY:-python}
WHAT=${1:-all}
TEXT='"*.jsonl", "*.csv", "LICENSES.md", "human_labels/*"'
case $WHAT in
  all)     PATTERNS="[$TEXT, \"mixture/*\", \"speech/*\", \"noise/*\"]" ;;
  mixture) PATTERNS="[$TEXT, \"mixture/*\"]" ;;
  text)    PATTERNS="[$TEXT]" ;;
  build)   PATTERNS="[$TEXT, \"build/*\"]" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
$PY - "$REPO" "$PATTERNS" <<'EOF'
import json, sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir="data", allow_patterns=json.loads(sys.argv[2]))
EOF
if [ "$WHAT" = build ]; then
  for z in data/build/material.zip data/build/speech-takes.zip; do
    echo "=== unpacking $z"
    $PY -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$ROOT"
  done
fi
echo "done: data/ ($(find data -name '*.wav' | wc -l) clips' audio files, metadata in data/metadata.jsonl)"

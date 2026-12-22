# Data generation

The code that builds AAC-Bench from its scenario list: the requests and lines, the speech (Qwen3-TTS), the
acoustic scenes, the mixing, the checks and the metadata.

```
aac_bench_scenarios.jsonl   the scenario list: place, what happens, the request, the five labels, variants
MATERIALS.csv               the recordings the release uses (all CC0 / CC-BY / CC-PDDC), with their sources
material/                   (download) the recordings, one folder per sound class, cut_metadata.json + LICENSE.txt each
pipeline/
  conf/config.yaml          paths, speech levels, checks
  conf/bench/bench.yaml     rooms, furniture, positions, sound levels, timing
  conf/bench/scenarios.yaml each scenario as ordered beats (its header documents the format)
  conf/bench/requests.yaml  rules for the varied requests
  conf/bench/content.yaml   the requests and lines already written (generated with an LLM, then checked)
  src/vrda/                 sampling, room acoustics, rendering, mixing, checks, metadata
  tools/                    build_bench.py (plan + scenes), gen_speech_qwen.py (TTS), gen_content.py (LLM text)
  assets/speech/en/bench/   (download) the speech takes the release was built from
```

Get the recordings and the speech takes once: `bash scripts/download_data.sh build` (from the repository root).

## Rebuild the release

`bash scripts/reproduce_audio.sh` (no GPU, no TTS): it renders `data/recipes.jsonl` - every choice already made
for every clip - and checks each file against the sha256 in `data/metadata.jsonl`. The render is deterministic: bit-identical on
the same platform; across CPUs / library builds, floating-point differences can move about 0.01% of the samples by
1 LSB. By hand:

```sh
cd pipeline
pip install -r requirements.txt
export PYTHONPATH=src
python -m vrda.index --config conf/config.yaml          # index the recordings -> manifests/materials.parquet
python -m vrda.cache --config conf/config.yaml          # decode them to 16 kHz mono -> .cache/events
python -m vrda.speech_index --config conf/config.yaml   # index the speech takes -> manifests/speech.csv
python -m vrda.render --config conf/config.yaml --set bench --recipes ../../data/recipes.jsonl --workers 8
python -m vrda.qc --config conf/config.yaml --set bench --workers 8
python -m vrda.metadata --config conf/config.yaml --set bench
```

## Build from scratch (new speech, new scenes)

```sh
cd pipeline
pip install -r requirements.txt               # + tools/requirements-qwen.txt for the speech (GPU)
export PYTHONPATH=src

python tools/build_bench.py speech            # the speech list -> conf/speech_bench.yaml, manifests/bench_plan.csv
python -m vrda.index --config conf/config.yaml && python -m vrda.cache --config conf/config.yaml
python tools/build_bench.py check             # every sample can be built (on stand-in speech lengths)
python tools/gen_speech_qwen.py --device cuda:0 --config conf/speech_bench.yaml --skip-existing
python -m vrda.speech_index --config conf/config.yaml
python tools/build_bench.py scenes            # the scenes, on the real speech lengths -> conf/scene/bench/
python -m vrda.render --config conf/config.yaml --set bench --workers 8
python -m vrda.qc --config conf/config.yaml --set bench --workers 8
python -m vrda.metadata --config conf/config.yaml --set bench
```

Output: `out/bench/{mixture,speech,noise,others}/<place>/<sample_id>.wav` (16 kHz mono PCM16; mixture = speech +
noise exactly; others = the other voices, part of noise), `out/bench/metadata.jsonl`, `recipes.jsonl`, `index.csv`.

- TTS takes are named by their content (text + voice + settings), so pairs share one file and a changed line gets a
  new one; `--skip-existing` keeps every take already made. `--shard I/N` splits the work over processes.
- Speech generated on other hardware differs slightly from the released takes, and the scenes follow its length:
  for the exact release, use the downloaded takes (they are already in place after `download_data.sh build`, so
  `gen_speech_qwen.py --skip-existing` makes nothing new).
- `vrda.qc` is the correctness gate: additivity, determinism, SNR, clipping, and the timing the labels rest on
  (e.g. an alarm still sounding during the request, a doorbell over before the reply).
- `content.yaml` already holds every request and line. To write new ones, `tools/gen_content.py` calls an LLM
  through a `CodexClient` interface: replace it with your own client.
- New scenarios: add a row to `aac_bench_scenarios.jsonl` and its beats to `conf/bench/scenarios.yaml`; a sound class
  a scenario uses needs recordings in `material/<class>/` and a level in `conf/bench/bench.yaml > levels`. Only
  CC0 / CC-BY / CC-PDDC recordings are accepted (`config.yaml > license.allowed_spdx`).

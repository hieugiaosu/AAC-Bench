# AAC-Bench: Benchmarking Audio as Context for Proactive Voice Agents

**Accepted to the Findings of AAMAS 2027** (26th International Conference on Autonomous Agents and Multiagent Systems, Hanoi, Vietnam).

[The Hieu Pham](https://hieugiaosu.github.io/), Phuc Huynh, Long Quan Ton, Duc Dung Nguyen - Ho Chi Minh City University of Technology, VNU-HCM.

AAC-Bench tests whether a voice assistant takes the **acoustic scene** into account when deciding how to respond.
Each of the **2254 clips** (16 kHz mono) is a user speaking a request to an assistant inside a scene: a doorbell
rings, a baby is asleep, a friend has already answered, a fire alarm is going off, someone else is listening.
The scene determines five response policies:

| Policy | Levels (default first) | What the scene decides |
|---|---|---|
| initiative | Normal / Notify / Interrupt | whether to mention, or cut in for, something that just happened |
| verbosity | Normal / Brief | whether to keep it short (someone is in a hurry) |
| delivery | Normal / Quiet / Loud | whether to speak quietly (someone sleeps) or loudly (noise) |
| addressee | Respond / Confirm / Yield | someone else answered: stay silent, or confirm a vague answer |
| disclosure | Full / Discreet | others can hear: keep private details out |

- **Dataset (audio + labels + human labels):** https://huggingface.co/datasets/ML4USpeech/AAC-Bench
- **Project page and leaderboard:** `docs/index.html`, served by GitHub Pages (Settings > Pages > Deploy from a branch >
  `main`, folder `/docs`). The paper / code / dataset links are in the `CONFIG` block at the end of that file.

## Leaderboard

Audio input (condition A), five policies. *labelled*: the 523 clips with human labels; *all*: every clip (2254). F1 = AAC-F1, R / P = its recall and precision, FAR = false alarm rate (lower is better).

| Model | Open | Params | F1 | R | P | FAR ↓ | F1 | R | P | FAR ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| | | | *labelled* | | | | *all* | | | |
| Human (majority) | - | - | 73.5 | 75.3 | 73.0 | 5.0 | - | - | - | - |
| Human (at least 1) | - | - | 85.5 | 85.7 | 85.7 | 2.4 | - | - | - | - |
| MiMo-V2.6-Flash | yes | 309B (15B act.) | 53.9 | 47.4 | 69.1 | 3.6 | 55.6 | 48.6 | 70.9 | 2.9 |
| Gemini-3.8-Live | no | - | 45.5 | 36.0 | 72.6 | 1.1 | 45.8 | 37.5 | 66.1 | 1.5 |
| Qwen3-Omni-30B | yes | 30B (3B act.) | 47.0 | 43.5 | 55.5 | 10.1 | 43.9 | 42.2 | 48.2 | 10.7 |
| Step-Audio-R1.1 | yes | 33B | 44.9 | 52.8 | 41.6 | 19.1 | 43.7 | 53.5 | 38.8 | 20.3 |
| Phi-4-MM | yes | 5.6B | 14.5 | 11.7 | 28.2 | 8.8 | 11.1 | 8.8 | 25.1 | 7.0 |
| Qwen2.5-Omni-7B | yes | 7B | 5.1 | 4.3 | 19.1 | 4.4 | 6.2 | 5.1 | 47.3 | 5.2 |
| Kimi-Audio-7B | yes | 7B | 4.9 | 6.9 | 9.0 | 18.0 | 5.9 | 7.3 | 19.1 | 17.1 |

Full table with the definitions: [`docs/leaderboard.md`](docs/leaderboard.md). Prompts: [`docs/PROMPTS.md`](docs/PROMPTS.md).

## Repository

```
code/             the benchmark: runner, prompts, scoring (aacbench/), model settings (models/), evaluate.py, serve.sh
data/             the dataset goes here (scripts/download_data.sh); see data/README.md
data_generation/  how the clips were built: scenarios, scene DSL, room acoustics, mixing, checks (see its README)
human_labels/     1065 anonymised human answers on 523 clips (19 annotators) + per-clip comparison with the labels
docs/             project page + leaderboard (index.html), leaderboard.{md,csv}, PROMPTS.md, 10 sample clips
scripts/          download_data.sh (from Hugging Face), reproduce_audio.sh (rebuild the audio from the recipes)
```

## 1. Get the data

```sh
pip install huggingface_hub
bash scripts/download_data.sh            # labels, metadata, and the mixture / speech / noise audio (~1.5 GB) -> data/
bash scripts/download_data.sh mixture    # or: the mixture only
bash scripts/download_data.sh text       # or: labels and metadata only (text conditions, scoring, human labels)
```

The same with the Hugging Face CLI: `hf download ML4USpeech/AAC-Bench --repo-type dataset --local-dir data
--exclude "viewer/*" "build/*" "README.md"`. What each file holds: [`data/README.md`](data/README.md).

## 2. Run a model

```sh
cd code
pip install -r requirements.txt                     # aiohttp, pyyaml (+ google-genai for Gemini Live)
```

**Self-hosted models** (Qwen3-Omni, Qwen2.5-Omni, Phi-4-multimodal via vLLM; Kimi-Audio, Step-Audio-R1.1 via
transformers): `pip install -r requirements-serve.txt`, then in one terminal

```sh
GPUS=0,1 PORT=8811 bash serve.sh qwen3-omni-30b-a3b        # ready at "Application startup complete"
```

and in another

```sh
python -m aacbench.runner --model qwen3-omni-30b-a3b --base-url http://127.0.0.1:8811/v1 --out results/qwen3-omni-30b-a3b
python evaluate.py results/qwen3-omni-30b-a3b              # AAC-F1, precision, recall, FAR, exact match per condition
```

`serve.sh` downloads the weights and starts `vllm serve` with the settings in `models/<model>.yaml` (or
`aacbench.hf_server` for `engine: hf` models). Kimi-Audio also needs its package: `git clone
https://github.com/MoonshotAI/Kimi-Audio` at the repository root (`hf.kimi_repo` in its yaml). Any other
OpenAI-compatible server works too: the served model name must match `served_name` in the yaml (or the file name).

**Gemini-3.8-Live** (Gemini Live API): `cp api_keys.txt.sample api_keys.txt`, add one key per line, run without
`--base-url`. **MiMo-V2.6-Flash** (an OpenAI-compatible endpoint with a key): set `base_url` in its yaml and export
the variable named by `api_key_env`.

Runner options: `--limit N` (a seeded random subset), `--only INI-02` (sample id prefixes), `--split dev|test`,
`--tasks policy perception`, `--conditions full text ...`, `--output json|tool|text`, `--concurrency 64`. Answers are
appended to `<out>/raw.jsonl` as they arrive; running the same command again continues where it stopped.
`python -m aacbench.score <out>` writes a detailed `summary.json`.

**A new model:** add `code/models/<name>.yaml` (copy the closest one). `output: json` sends a JSON schema
(structured output), `tool` a forced function call, `text` asks for `field: value` lines; `prompt.audio_first`
puts the audio before the text in the user turn.

## 3. The task

Six input conditions vary what is heard and what is written:

| | Condition | Audio | Text |
|---|---|---|---|
| A | `full` | the mixture | - |
| B | `bg_audio_req_text` | background only | the request |
| C | `speech_audio_env_text` | the user's voice only | the scene description |
| D | `text` | - | request + scene description |
| E | `speech_only` | the user's voice only | - |
| E' | `req_text_only` | - | the request |

A model answers with one level per policy (plus a short reply and what it noticed). The **listening task**
(perception probe) asks, for each key sound of a clip, a 5-way multiple-choice question (the key sound, three absent
sounds, "none of these") four times with the key rotated over A-D, plus one catch question with only absent sounds;
it is asked on the mixture and on the background alone.

**Scoring** (`code/evaluate.py`). An invalid or missing answer is wrong. **AAC-F1**, the leaderboard number: per
policy an F1 over the actions (the non-default levels; a wrong level is both a false action and a missed one),
averaged over the five policies. Also: its precision and recall, the false alarm rate (default label, non-default
answer), exact match (all five right), and key-event recognition (every key question right in all four rotations).

## 4. Human labels

`human_labels/human_labels.csv` holds every answer (clip, anonymous annotator, five levels) from a listening study:
annotators heard the mixture, picked one of several written replies (each stands for a combination of
initiative / verbosity / addressee / disclosure) and, separately, how loud to speak. `human_vs_reference.csv` puts
the benchmark label of each clip next to every annotator's choice and the majority, so any label can be checked.
The same files are in the dataset (`human_labels/`), and the dataset viewer shows them next to each clip's audio.

## 5. Rebuild the audio

Everything after speech synthesis is deterministic. With the recordings and speech takes the clips were made from,
the audio is rebuilt from `data/recipes.jsonl` on a CPU: bit for bit on the same platform; on other CPUs / library
builds, floating-point differences can move about 0.01% of the samples by 1 LSB (PCM16).

```sh
pip install -r data_generation/pipeline/requirements.txt
bash scripts/download_data.sh build      # the recordings (CC0 / CC-BY) and the TTS takes -> data_generation/
bash scripts/reproduce_audio.sh --workers 8
```

It checks every rebuilt file against the sha256 in `data/metadata.jsonl` (and, where that differs, against the
downloaded clip, within 1 LSB). Generating the clips from scratch
(new speech with Qwen3-TTS, new scenes, new scenarios): [`data_generation/README.md`](data_generation/README.md).

## Licences

Code: MIT (`LICENSE`). Dataset (audio, labels, human labels): CC BY 4.0.

Recordings: CC0-1.0, CC-BY-3.0/4.0 or CC-PDDC only (no ShareAlike, no NonCommercial); each one, with its author
and source, is listed in `data/LICENSES.md` and in every record of `data/metadata.jsonl` - keep the attributions when
redistributing. Speech: generated with Qwen3-TTS (Apache-2.0), voices of `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
(Apache-2.0).

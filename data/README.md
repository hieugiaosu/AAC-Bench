# data/

Empty in the repository: `bash scripts/download_data.sh` fills it from
[ML4USpeech/AAC-Bench](https://huggingface.co/datasets/ML4USpeech/AAC-Bench). After the download:

```
metadata.jsonl        one record per clip (2254): the labels, the scene, every sound and its licence, sha256 of each stem
index.csv             one row per clip: labels (label_<policy>), request, scene description, split, levels, sounds
probes.jsonl          the listening-task questions of each clip
recipes.jsonl         everything needed to rebuild each clip (scripts/reproduce_audio.sh)
LICENSES.md           every recording used, with author, licence and source
human_labels/         human answers + their comparison with the labels (same as ../human_labels/)
mixture/<place>/<sample_id>.wav    what the model hears (condition A)
speech/<place>/<sample_id>.wav     the user's voice only
noise/<place>/<sample_id>.wav      everything else; mixture == speech + noise, sample for sample
build/                (download_data.sh build) the recordings and speech takes, zipped
```

Audio: 16 kHz, mono, PCM16. `<place>`: `in_house`, `public_indoor`, `outdoor`, `public_transport`. A sample id is
`<scenario>_v<variant>`, e.g. `INH-01_v03`.

**The labels** are in `metadata.jsonl > scenario.labels` (and `index.csv > label_<policy>`): one level for each of
initiative, verbosity, delivery, addressee, disclosure. They follow from the scenario's design (what the scene
contains and when), and the timing they rest on is checked on the rendered audio. `scenario.section` names the
scenario family (e.g. `Initiative: Interrupt`, `Hard negative: ...`, `All-default control`); `split` is dev / test,
and clips that share a request, voice and recordings but differ in the scene (a minimal pair) share a `pair_group`.

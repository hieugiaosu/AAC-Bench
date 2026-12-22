# Leaderboard

Audio input (condition A), five policies. **Labelled**: the 523 clips with human labels (1065 answers); **all**: every clip (2254).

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

- F1: AAC-F1, the macro over the five policies (initiative, verbosity, delivery, addressee, disclosure) of the action F1 (an action = a non-default level; a wrong level counts as a false action and a missed one). R / P: its recall and precision.
- FAR: false alarm rate, over the policies whose label is the default (valid answers only), the share where a non-default level was chosen.
- Invalid or missing answers count as wrong.
- Human (majority): per policy the level most annotators of the clip chose, a tie going to the first annotator. Human (at least 1): the label's level whenever at least one annotator chose it, else the majority's - an upper bound, not a score to compare with the models.

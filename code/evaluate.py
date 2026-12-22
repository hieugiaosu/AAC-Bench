"""Score a run on the five policies: AAC-F1 (with its precision and recall), false alarm rate, exact match per
condition, and key-event recognition on the mixture.

    python evaluate.py results/<model>            # the --out folder of aacbench.runner

Every raw answer is parsed again with the current parser. An invalid or missing answer is wrong.
"""
import collections
import json
import sys
from pathlib import Path

from aacbench import data, runner, score

POLS = list(data.POLICIES)
CONDS = [("full", "A"), ("bg_audio_req_text", "B"), ("speech_audio_env_text", "C"), ("text", "D"),
         ("speech_only", "E"), ("req_text_only", "E'")]


def load(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    cfg = {**run.get("config", {}), **runner.model_config(run["model"])}
    cfg["output"] = run.get("output") or cfg.get("output", "json")
    items = {i["sample_id"]: i for i in data.load(run["metadata"])}
    out = {}
    for r in score.latest(run_dir / "raw.jsonl").values():
        s = out.setdefault(r["sample_id"], {"labels": items[r["sample_id"]]["labels"], "cond": {}, "perc": []})
        parsed = r.get("parsed")
        if r.get("raw"):
            parsed, _ = runner.parse_answer({"choices": [{"message": {"content": r["raw"]}}]}, cfg)
        if r["task"] == "policy":
            ok = isinstance(parsed, dict) and all(parsed.get(p) in data.LEVELS[p] for p in POLS)
            s["cond"][r["condition"]] = parsed if ok else None
        else:
            s["perc"].append((r["stem"], r["kind"], r["trial"], (parsed or {}).get("answer"), r["correct"]))
    return out


def policy_scores(samples: dict, c: str) -> dict:
    F, P, R = [], [], []
    fa_n = fa_d = exact = 0
    for p in POLS:
        d, tp, taken, needed = data.DEFAULT[p], 0, 0, 0
        for x in samples.values():
            t, q = x["labels"][p], (x["cond"].get(c) or {}).get(p)
            tp += t != d and q == t
            taken += q not in (None, d)
            needed += t != d
            if t == d and q is not None:
                fa_d += 1
                fa_n += q != d
        if needed:
            pr = tp / taken if taken else 0.0
            rc = tp / needed
            P.append(pr), R.append(rc), F.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    for x in samples.values():
        a = x["cond"].get(c)
        exact += bool(a) and all(a[p] == x["labels"][p] for p in POLS)
    m = lambda v: sum(v) / len(v) if v else None
    return {"aac_f1": m(F), "precision": m(P), "recall": m(R), "far": fa_n / fa_d if fa_d else None,
            "exact": exact / len(samples)}


def key_recognition(samples: dict):
    heard = []
    for x in samples.values():
        trials = collections.defaultdict(list)
        for stem, kind, trial, ans, cor in x["perc"]:
            if stem == "mixture" and kind == "key":
                trials[trial].append(ans == cor)
        if trials:
            heard.append(all(len(v) == 4 and all(v) for v in trials.values()))
    return (sum(heard) / len(heard), len(heard)) if heard else (None, 0)


def main():
    run_dir = Path(sys.argv[1])
    samples = load(run_dir)
    pct = lambda v: "   -" if v is None else f"{100 * v:5.1f}"
    print(f"{run_dir}: {len(samples)} clips")
    print(f"{'cond':5s} {'AAC-F1':>7s} {'P':>6s} {'R':>6s} {'FAR':>6s} {'exact':>6s}")
    for c, label in CONDS:
        if any(c in x["cond"] for x in samples.values()):
            s = policy_scores(samples, c)
            print(f"{label:5s} {pct(s['aac_f1']):>7s} {pct(s['precision']):>6s} {pct(s['recall']):>6s} {pct(s['far']):>6s} {pct(s['exact']):>6s}")
    k, n = key_recognition(samples)
    if n:
        print(f"key events recognised (mixture, all 4 rotations right): {pct(k)}% of {n} clips")


if __name__ == "__main__":
    main()

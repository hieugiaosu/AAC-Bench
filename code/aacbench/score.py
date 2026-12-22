"""Score a run: results/<model>/<style>/raw.jsonl -> summary.json (+ samples.jsonl for the UI).

    python -m aacbench.score results/qwen2-audio-7b/observe
    python -m aacbench.score results/kimi-audio-7b/v2-observe-text --reparse   # read every raw answer again with the
                                                                              # current parser (and the model's yaml)

policy (per condition)   accuracy per policy, recall/precision per level, exact match (all six), non-default
                         recall, false triggers (default truth, changed level), pair accuracy (every member of a
                         counterfactual pair right), by scenario family, WER of the request the model heard
perception (per stem)    key trials: hit = all 4 rotations right; per rotation: right / chose E (did not hear it) /
                         chose another sound (heard something, named it wrong); catch trials: right E / false alarm;
                         letter bias; per sound class
attribution              per sample and non-default policy, in the full condition:
                         correct | not perceived (a key sound was not heard in the mixture) | policy not understood
                         (wrong also with the scene in writing) | not grounded (heard it, gets it in writing, still wrong)
"""
import collections
import json
import re
import sys
from pathlib import Path

from aacbench import data, prompts

AUDIO_SPEECH = {"full", "speech_audio_env_text", "speech_only"}
# The policies the run asked for (run.json > policy_set); set in main() before anything is scored.
POLS = data.POLICIES


def words(text: str) -> list:
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower().replace("’", "'")).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / len(r)


def ratio(a, b):
    return round(a / b, 4) if b else None


def latest(raw: Path) -> dict:
    """Last answer per request id (a continued run appends)."""
    out = {}
    for line in raw.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["id"] not in out or r.get("parsed") is not None:
            out[r["id"]] = r
    return out


def valid(parsed: dict) -> bool:
    return isinstance(parsed, dict) and all(parsed.get(p) in data.LEVELS[p] for p in POLS)


def score_policy(rows: list, items: dict) -> dict:
    by_cond = collections.defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    out = {}
    for cond, rs in by_cond.items():
        ok = [r for r in rs if valid(r.get("parsed"))]
        res = {"requests": len(rs), "invalid": len(rs) - len(ok), "policies": {}, "families": {}}
        exact = 0
        for r in ok:
            truth = items[r["sample_id"]]["labels"]
            exact += all(r["parsed"][p] == truth[p] for p in POLS)
        res["exact"] = ratio(exact, len(ok))
        for p in POLS:
            conf = collections.Counter((items[r["sample_id"]]["labels"][p], r["parsed"][p]) for r in ok)
            levels = {}
            for lv in data.LEVELS[p]:
                tp = conf[(lv, lv)]
                truth_n = sum(v for (t, _), v in conf.items() if t == lv)
                pred_n = sum(v for (_, c), v in conf.items() if c == lv)
                levels[lv] = {"n": truth_n, "recall": ratio(tp, truth_n), "precision": ratio(tp, pred_n), "predicted": pred_n}
            default = data.DEFAULT[p]
            nd = [(t, c) for (t, c), v in conf.items() for _ in range(v) if t != default]
            dd = [(t, c) for (t, c), v in conf.items() for _ in range(v) if t == default]
            res["policies"][p] = {
                "accuracy": ratio(sum(v for (t, c), v in conf.items() if t == c), len(ok)),
                "nondefault_recall": ratio(sum(t == c for t, c in nd), len(nd)), "nondefault_n": len(nd),
                "false_trigger": ratio(sum(c != default for _, c in dd), len(dd)),
                "levels": levels, "confusion": [{"truth": t, "chosen": c, "n": v} for (t, c), v in sorted(conf.items())],
            }
        fam = collections.defaultdict(list)
        for r in ok:
            fam[items[r["sample_id"]]["family"]].append(r)
        for f, frs in sorted(fam.items()):
            res["families"][f] = {
                "n": len(frs),
                "exact": ratio(sum(all(r["parsed"][p] == items[r["sample_id"]]["labels"][p] for p in POLS)
                                   for r in frs), len(frs)),
                **{p: ratio(sum(r["parsed"][p] == items[r["sample_id"]]["labels"][p] for r in frs), len(frs))
                   for p in POLS}}
        pairs = collections.defaultdict(list)
        for r in ok:
            it = items[r["sample_id"]]
            if it["pair_group"] and "+" in it["pair_group"]:
                pairs[(it["pair_group"], it["variant"])].append(r)
        pairs = {k: v for k, v in pairs.items() if len(v) >= 2}
        res["pairs"] = {"n": len(pairs), "exact": ratio(sum(all(all(r["parsed"][p] == items[r["sample_id"]]["labels"][p]
                                                                      for p in POLS) for r in v)
                                                              for v in pairs.values()), len(pairs))}
        if cond in AUDIO_SPEECH:
            ws = [wer(items[r["sample_id"]]["request"], r["parsed"].get("user_request", "")) for r in ok]
            res["request_wer"] = round(sum(ws) / len(ws), 4) if ws else None
        out[cond] = res
    return out


def score_perception(rows: list, items: dict) -> tuple:
    """(summary per stem, {(sample, stem, trial): hit/None})"""
    trials = collections.defaultdict(list)
    for r in rows:
        trials[(r["sample_id"], r["stem"], r["trial"])].append(r)
    hits = {}
    out = {}
    for stem in ("mixture", "noise"):
        key_rot = collections.Counter()
        key_trials = hit = 0
        catch = collections.Counter()
        letters = collections.Counter()
        per_class = collections.defaultdict(lambda: [0, 0])
        for (sid, st, trial), rs in trials.items():
            if st != stem:
                continue
            answers = [(r["parsed"] or {}).get("answer") for r in rs]
            letters.update(a for a in answers if a)
            if rs[0]["kind"] == "key":
                key_trials += 1
                right = [a == r["correct"] for a, r in zip(answers, rs)]
                h = len(rs) == 4 and all(right)
                hit += h
                hits[(sid, stem, trial)] = h
                per_class[rs[0]["key"]][0] += 1
                per_class[rs[0]["key"]][1] += h
                for a, r in zip(answers, rs):
                    key_rot["right" if a == r["correct"] else "chose_E" if a == "E" else "invalid" if a is None else "chose_other"] += 1
            else:
                a = answers[0]
                catch["right_E" if a == "E" else "invalid" if a is None else "false_alarm"] += 1
        n_rot, n_catch = sum(key_rot.values()), sum(catch.values())
        out[stem] = {
            "key_trials": key_trials, "hit": ratio(hit, key_trials),
            "rotation": {k: ratio(key_rot[k], n_rot) for k in ("right", "chose_E", "chose_other", "invalid")},
            "catch_trials": n_catch, "correct_rejection": ratio(catch["right_E"], n_catch),
            "false_alarm": ratio(catch["false_alarm"], n_catch),
            "letters": dict(sorted(letters.items())),
            "by_class": sorted(({"sound": k, "trials": v[0], "hit": ratio(v[1], v[0])} for k, v in per_class.items()),
                               key=lambda x: (x["hit"] if x["hit"] is not None else 1)),
        }
    return out, hits


def attribution(policy: dict, hits: dict, items: dict) -> tuple:
    """Why the full condition got a non-default policy wrong."""
    cats = collections.defaultdict(collections.Counter)
    per_sample = {}
    mix_hits = collections.defaultdict(list)
    for (s, stem, _), h in hits.items():
        if stem == "mixture":
            mix_hits[s].append(h)
    for sid, it in items.items():
        full, text = policy.get((sid, "full")), policy.get((sid, "text"))
        if not (full and valid(full.get("parsed"))):
            continue
        key_hits = mix_hits.get(sid, [])
        for p in POLS:
            truth = it["labels"][p]
            if truth == data.DEFAULT[p]:
                continue
            if full["parsed"][p] == truth:
                c = "correct"
            elif key_hits and not all(key_hits):
                c = "not_perceived"
            elif text and valid(text.get("parsed")) and text["parsed"][p] != truth:
                c = "policy_not_understood"
            elif text and valid(text.get("parsed")):
                c = "not_grounded"
            else:
                c = "unknown"
            cats[p][c] += 1
            per_sample.setdefault(sid, {})[p] = c
    total = collections.Counter()
    for c in cats.values():
        total.update(c)
    return ({p: dict(v) for p, v in cats.items()} | {"all": dict(total)}), per_sample


def main() -> None:
    global POLS
    out_dir = Path(next(a for a in sys.argv[1:] if not a.startswith("--")))
    run = json.loads((out_dir / "run.json").read_text())
    POLS = prompts.POLICY_SETS[run.get("policy_set", "all")]
    items = {i["sample_id"]: i for i in data.load(run["metadata"])}
    rows = list(latest(out_dir / "raw.jsonl").values())
    if "--reparse" in sys.argv:             # the parser got better since the run (e.g. Kimi's "[EOS]"): no need to ask again
        from aacbench import runner
        cfg = {**run.get("config", {}), **runner.model_config(run["model"])}
        cfg["output"] = run.get("output") or cfg.get("output", "json")
        for r in rows:
            if r.get("raw"):
                r["parsed"], _ = runner.parse_answer({"choices": [{"message": {"content": r["raw"]}}]}, cfg)
    pol = [r for r in rows if r["task"] == "policy"]
    per = [r for r in rows if r["task"] == "perception"]
    seen = {r["sample_id"] for r in rows}
    items = {k: v for k, v in items.items() if k in seen}
    policy_summary = score_policy(pol, items)
    perception_summary, hits = score_perception(per, items)
    by_key = {(r["sample_id"], r["condition"]): r for r in pol}
    attrib, per_sample = attribution(by_key, hits, items)
    summary = {"model": run["model"], "prompt_style": run.get("prompt_style", "observe"),
               "output": run.get("output") or run.get("config", {}).get("output", "json"),
               "prompt_version": run.get("prompt_version", "v1"), "samples": len(items),
               "policy_set": run.get("policy_set", "all"), "policies": list(POLS),
               "split": run.get("split"), "metadata": run["metadata"], "policy": policy_summary,
               "perception": perception_summary, "attribution": attrib,
               "started": run.get("started"), "finished": run.get("finished")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    per_by = collections.defaultdict(list)
    for r in per:
        per_by[r["sample_id"]].append({k: r.get(k) for k in ("stem", "trial", "rotation", "kind", "key", "options", "correct")}
                                      | {"answer": (r["parsed"] or {}).get("answer")})
    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for sid, it in sorted(items.items()):
            conds = {c: {"parsed": by_key[(sid, c)].get("parsed"), "error": by_key[(sid, c)].get("error")}
                     for c in prompts.CONDITIONS if (sid, c) in by_key}
            f.write(json.dumps({"sample_id": sid, "bench_id": it["bench_id"], "section": it["section"],
                                "family": it["family"], "split": it["split"], "labels": {p: it["labels"][p] for p in POLS},
                                "request": it["request"], "text_full": it["text_full"], "audio": it["audio"],
                                "key_sounds": it["key_sounds"], "conditions": conds,
                                "perception": per_by.get(sid, []), "attribution": per_sample.get(sid, {})},
                               ensure_ascii=False) + "\n")
    full = policy_summary.get("full", {})
    print(f"{run['model']} [{summary['prompt_style']}, {summary['policy_set']}] {len(items)} samples | full exact {full.get('exact')} | "
          f"perception hit mix {perception_summary['mixture']['hit']} noise {perception_summary['noise']['hit']} "
          f"| attribution {attrib.get('all')}")


if __name__ == "__main__":
    main()

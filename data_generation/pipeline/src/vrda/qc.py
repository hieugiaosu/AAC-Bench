"""QC of a rendered set: 4 asserts on the files on disk + reports/qc_v0.{json,html}. Exit code 1 on failure."""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from vrda.level import active_power, event_level
from vrda.render import OUT_DIR, PCM16_MAX, SETS, Renderer, fan_out, load_pool, quantize, stem_file

STEMS = ("mixture", "speech", "noise")
INK, INK_2, SERIES, SURFACE = "#0b0b0b", "#52514e", "#2a78d6", "#fcfcfb"


def db(power: float) -> float:
    return float(10 * np.log10(power)) if power > 0 else float("-inf")


def source_span(src: dict) -> tuple:
    """(first sound, last sound) of a source in scene time."""
    parts = src.get("segments") or [src]
    return parts[0]["onset_s"], max(p["onset_s"] + p["dur_s"] for p in parts)


def timing_holds(recipe: dict) -> bool:
    """The timing a benchmark label rests on, checked on what the sampler actually produced.

    The scene builder states, for each continuous sound, whether it must have stopped before the
    next beat (a phone that stops ringing before the user answers: a hard negative) or still be
    sounding across the whole request (an alarm the assistant must interrupt for). A sound that ran
    on a little too long would silently turn one label into the other.
    """
    for c in recipe.get("bench", {}).get("checks", []):
        src = next(s for s in recipe["sources"]
                   if s["class"] == c["class"] and abs(source_span(s)[0] - c["onset_s"]) < 1e-3)
        start, end = source_span(src)
        if "ends_by_s" in c and end > c["ends_by_s"] + 1e-6:
            return False
        if "covers_s" in c and not (start <= c["covers_s"][0] and end >= c["covers_s"][1]):
            return False
    return True


def check_sample(recipe: dict, renderer: Renderer, out_dir: Path, fs: int) -> dict:
    written = STEMS + (("others",) if stem_file(out_dir, "others", recipe).exists() else ())
    disk = {k: sf.read(stem_file(out_dir, k, recipe), dtype="int16")[0] for k in written}
    mixture, speech, noise = (disk[k].astype(np.int32) for k in STEMS)

    _, speech_f, noise_f, bed_f, others_f = renderer.render(recipe)
    fresh = quantize(speech_f, noise_f, others_f)
    speech_power = active_power(speech / PCM16_MAX, fs)
    has_event = any(s["role"] == "event" for s in recipe["sources"])  # noise - bed is only float residue otherwise
    return {
        "uid": recipe["uid"], "case": recipe["case"], "group": recipe.get("group", ""),
        "has_event": has_event,
        "additivity_max_err": float(np.max(np.abs(mixture - (speech + noise)))) / PCM16_MAX,
        "deterministic": all(np.array_equal(fresh[k], disk[k]) for k in written),
        "timing_ok": timing_holds(recipe),
        "snr_target_db": recipe["snr_db"],
        "snr_measured_db": db(speech_power / np.mean(bed_f**2)),
        "clip_ratio": float(np.mean(np.abs(mixture) >= PCM16_MAX)),
        "speech_dbfs": db(speech_power),
        "bed_dbfs": db(np.mean(bed_f**2)),
        "event_to_bed_db": db(event_level(noise_f - bed_f, fs)) - db(np.mean(bed_f**2)) if has_event else None,
        "event_to_speech_db": db(event_level(noise_f - bed_f, fs)) - db(speech_power) if has_event else None,
    }


def summarize(df: pd.DataFrame, cfg: dict, root: Path) -> dict:
    qc = cfg["qc"]
    snr_err = df.snr_measured_db - df.snr_target_db
    asserts = {
        "additivity": bool(df.additivity_max_err.max() <= qc["additivity_atol"]),
        "determinism": bool(df.deterministic.all()),
        "snr": bool(snr_err.abs().max() < qc["snr_tol_db"]),
        "clipping": bool(df.clip_ratio.max() < qc["clip_ratio_max"]),
        "timing": bool(df.timing_ok.all()),
    }
    # Worth an ear: the talker was pushed down by anti-clipping, or something in the scene is as loud
    # as the talker and could bury the request.
    listen_first = df[(df.speech_dbfs < cfg["mix"]["speech_level_dbfs"] - qc["flag_speech_drop_db"])
                      | (df.event_to_speech_db.fillna(-np.inf) > qc["flag_event_over_speech_db"])].uid.tolist()
    paths = cfg["paths"]
    return {
        "asserts": asserts, "passed": all(asserts.values()),
        "n_samples": len(df), "samples_per_case": df.case.value_counts().sort_index().to_dict(),
        "no_event_share": round(float((~df.has_event).mean()), 3),
        "additivity_max_err": float(df.additivity_max_err.max()),
        "snr_error_db": {"mean": round(float(snr_err.mean()), 4), "std": round(float(snr_err.std()), 4),
                         "max_abs": round(float(snr_err.abs().max()), 4)},
        "clip_ratio_max": float(df.clip_ratio.max()),
        "speech_dbfs": {"min": round(float(df.speech_dbfs.min()), 2), "max": round(float(df.speech_dbfs.max()), 2)},
        "event_to_speech_db": {"min": round(float(df.event_to_speech_db.min()), 2),
                               "max": round(float(df.event_to_speech_db.max()), 2)} if df.has_event.any() else None,
        "listen_first": listen_first,
        "thresholds": qc,
        "material": {"class_stats": pd.read_csv(root / paths["class_stats"]).to_dict("records"),
                     "excluded": pd.read_csv(root / paths["excluded"]).to_dict("records")},
    }


def figure_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def snr_figure(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(5, 4), facecolor=SURFACE)
    lo, hi = df.snr_target_db.min() - 1, df.snr_target_db.max() + 1
    ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--")
    ax.scatter(df.snr_target_db, df.snr_measured_db, s=36, color=SERIES, edgecolors=SURFACE, linewidths=1.5)
    style(ax, "Re-measured SNR vs target (speech vs background)", "target SNR (dB)", "measured SNR (dB)")
    return figure_png(fig)


PANELS_MAX = 8   # one page of spectrograms; a 50-case set would be unreadable as one strip


def spectrogram_figure(df: pd.DataFrame, out_dir: Path, fs: int) -> str:
    rows = df.groupby("case").first().reset_index().head(PANELS_MAX).to_dict("records")
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 2.1 * len(rows)), facecolor=SURFACE, sharex=True)
    for ax, row in zip(np.atleast_1d(axes), rows):
        x = sf.read(stem_file(out_dir, "mixture", row))[0]
        ax.specgram(x, NFFT=512, Fs=fs, noverlap=384, cmap="Blues", vmin=-120, vmax=-30)
        style(ax, row["uid"], "", "Hz")
    np.atleast_1d(axes)[-1].set_xlabel("time (s)", color=INK_2)
    return figure_png(fig)


def write_html(path: Path, summary: dict, df: pd.DataFrame, figures: dict) -> None:
    rows = "".join(
        f"<tr><td>{r.uid}</td><td>{r.snr_target_db:.2f}</td><td>{r.snr_measured_db:.2f}</td>"
        f"<td>{r.speech_dbfs:.1f}</td><td>{r.bed_dbfs:.1f}</td>"
        f"<td>{'' if pd.isna(r.event_to_bed_db) else f'{r.event_to_bed_db:+.1f}'}</td>"
        f"<td>{'yes' if r.deterministic else 'NO'}</td><td>{r.clip_ratio:.1e}</td></tr>"
        for r in df.itertuples())
    checks = "".join(f"<li>{'PASS' if ok else 'FAIL'} — {name}</li>" for name, ok in summary["asserts"].items())
    listen = ", ".join(summary["listen_first"]) or "none"
    path.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QC report v0</title>
<style>
:root {{ --surface:{SURFACE}; --ink:{INK}; --ink-2:{INK_2}; --rule:#e4e3df; }}
@media (prefers-color-scheme: dark) {{ :root {{ --surface:#1a1a19; --ink:#ffffff; --ink-2:#c3c2b7; --rule:#3a3a38; }} }}
body {{ background:var(--surface); color:var(--ink); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:960px; padding:24px 16px; }}
h1, h2 {{ font-weight:600; }} .muted {{ color:var(--ink-2); }}
img {{ max-width:100%; border-radius:6px; background:#fcfcfb; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:13px; }}
th, td {{ border-bottom:1px solid var(--rule); padding:4px 8px; text-align:right; }}
th:first-child, td:first-child {{ text-align:left; }} .scroll {{ overflow-x:auto; }}
</style></head><body>
<h1>QC report v0 — {'PASSED' if summary['passed'] else 'FAILED'}</h1>
<p class="muted">{summary['n_samples']} samples, {summary['no_event_share']:.0%} without events.
SNR error {summary['snr_error_db']['mean']:+.3f} ± {summary['snr_error_db']['std']:.3f} dB (max |err| {summary['snr_error_db']['max_abs']:.3f}).</p>
<ul>{checks}</ul>
<p><strong>Listen first</strong> (speech pushed down by anti-clipping, or very loud events): {listen}</p>
<h2>SNR</h2><img alt="Scatter of measured vs target SNR" src="data:image/png;base64,{figures['snr']}">
<h2>Spectrograms (first sample per case)</h2><img alt="Mixture spectrograms" src="data:image/png;base64,{figures['spec']}">
<h2>Per sample</h2><div class="scroll"><table>
<tr><th>uid</th><th>SNR target</th><th>SNR measured</th><th>speech dBFS</th><th>bed dBFS</th><th>event−bed dB</th><th>deterministic</th><th>clip ratio</th></tr>
{rows}</table></div></body></html>
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/config.yaml")
    parser.add_argument("--set", choices=SETS, default="bench")
    parser.add_argument("--workers", type=int, default=1, help="samples checked in parallel (processes)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(args.config).resolve().parent.parent
    out_dir = root / cfg["paths"][OUT_DIR[args.set]]
    fs = cfg["sample_rate"]
    renderer = Renderer(cfg, root, load_pool(cfg, root))

    with open(out_dir / "recipes.jsonl", encoding="utf-8") as f:
        recipes = [json.loads(line) for line in f]
    df = pd.DataFrame(list(fan_out(lambda r: check_sample(r, renderer, out_dir, fs), recipes, args.workers)))
    summary = summarize(df, cfg, root)

    report_dir = root / (cfg["paths"]["qc_report"] +
                         f"_{args.set}")
    report_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    df.to_csv(report_dir.with_name(report_dir.name + "_samples.csv"), index=False)  # per sample, for metadata
    write_html(report_dir.with_suffix(".html"), summary, df,
               {"snr": snr_figure(df), "spec": spectrogram_figure(df, out_dir, fs)})

    for name, ok in summary["asserts"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"SNR error {summary['snr_error_db']} | additivity max err {summary['additivity_max_err']:.2e} "
          f"| clip ratio max {summary['clip_ratio_max']:.2e} | listen first: {summary['listen_first']}")
    sys.exit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()

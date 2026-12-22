"""Expressive English speech with Qwen3-TTS CustomVoice (run once, keep the WAVs).

Each take in conf/speech_bench.yaml names a built-in voice (bench.yaml > tts.voices) and an English
`instruct` - how the line is said (style + emotion, see build_bench.instruct). Takes are named by
their content (build_bench.py), so a finished take is reused by every later run and a rewritten line
becomes a new file. Several processes can share the work with --shard I/N (they can sit on the same
GPU); re-running with --skip-existing only fills what is missing.

The GPU is picked with --device (default cuda:2); the process only ever sees that one card.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path


def pick_gpu(argv: list) -> str:
    """Hide every other card before torch starts, so nothing lands on a GPU we were not given."""
    device = "cuda:2"
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv):
            device = argv[i + 1]
        elif arg.startswith("--device="):
            device = arg.split("=", 1)[1]
    if device.startswith("cuda:") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        return "cuda:0"
    return device


DEVICE = pick_gpu(sys.argv)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # the Xet download path fails on this server

import numpy as np  # noqa: E402 - after CUDA_VISIBLE_DEVICES is set
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

CODEC_HZ = 12            # Qwen3-TTS-12Hz: codec frames per second of audio


def looks_wrong(seconds: float, text) -> bool:
    words = len(" ".join(text).split() if isinstance(text, list) else str(text).split())
    return seconds > 1.0 * words + 3.0 or seconds < 0.15 * words


def say(model, text: str, utt: dict, cfg: dict, generation: dict) -> tuple:
    """One part of a take -> (audio, sample rate). The token budget follows the text, so a
    runaway generation stops instead of babbling for minutes."""
    words = len(text.split())
    budget = {"max_new_tokens": int(CODEC_HZ * (1.2 * words + 6))}
    wavs, sr = model.generate_custom_voice(text=text, speaker=utt["voice"], language=cfg["language"],
                                           instruct=utt.get("generation", {}).get("instruct") or None,
                                           **{**budget, **generation})
    return np.asarray(wavs[0], dtype=np.float64).reshape(-1), sr


def synthesize(model, utt: dict, cfg: dict, generation: dict) -> tuple:
    """One take. A `text` list is generated part by part and joined by exactly `gap_s` of silence:
    the model pauses where it likes on its own, which is not enough to leave a line hanging."""
    parts = utt["text"] if isinstance(utt["text"], list) else [utt["text"]]
    spoken, sr = [], None
    for part in parts:
        audio, sr = say(model, part, utt, cfg, generation)
        spoken.append(audio)
    gap = np.zeros(int(utt.get("gap_s", 0.0) * sr))
    return np.concatenate([x for part in spoken for x in (part, gap)][:-1]), sr


def selected(cfg: dict, args) -> list:
    """(key, utterance) this process generates: --case / --only filter, then its --shard of the rest."""
    todo = []
    for case, utt in sorted(cfg["utterances"].items()):
        if args.case and case != args.case:
            continue
        # --only matches a key prefix or a sample that hears the take (INI-02, INI-02_v03)
        if args.only and not any(name.startswith(tuple(args.only)) for name in [case, *utt.get("used_by", [])]):
            continue
        todo.append((case, utt))
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        todo = todo[i::n]
    return todo


def prune(cfg: dict, out_dir: Path) -> None:
    """Move takes no utterance asks for any more (a line was rewritten) to _stale/, out of the build."""
    wanted = {out_dir / f"{key}.wav" for key in cfg["utterances"]}
    moved = 0
    for path in sorted(out_dir.rglob("*.wav")):
        if "_stale" in path.parts or path in wanted:
            continue
        target = out_dir / "_stale" / path.relative_to(out_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        moved += 1
    print(f"prune: {moved} takes moved to {out_dir / '_stale'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/speech_bench.yaml")
    parser.add_argument("--case", help="regenerate one utterance only; the others keep their committed take")
    parser.add_argument("--out-dir", help="write takes elsewhere while choosing one")
    parser.add_argument("--skip-existing", action="store_true",
                        help="only generate what is missing; the committed takes stay as they are")
    parser.add_argument("--only", nargs="*", help="only takes whose key, or a sample using them, starts with one of these")
    parser.add_argument("--shard", help="I/N: this process takes every N-th utterance from I")
    parser.add_argument("--prune", action="store_true", help="move takes the config no longer lists to _stale/ and stop")
    parser.add_argument("--device", default="cuda:2", help="GPU to use (only this card is made visible)")
    parser.add_argument("--model", help="model id or local folder; default: `model` in the config")
    parser.add_argument("--attn", default="sdpa", help="attention implementation (sdpa, flash_attention_2, eager)")
    parser.add_argument("--retries", type=int, default=2,
                        help="a take whose length looks wrong is said again this many times, on derived seeds")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(args.out_dir or cfg["out_dir"])
    if args.prune:
        prune(cfg, out_dir)
        return
    todo = [(case, utt) for case, utt in selected(cfg, args)
            if not (args.skip_existing and (out_dir / f"{case}.wav").exists())]
    print(f"{len(todo)} takes to generate" + (f" (shard {args.shard})" if args.shard else "")
          + f" on {os.environ.get('CUDA_VISIBLE_DEVICES', DEVICE)}")
    if not todo:
        return
    cuda = DEVICE.startswith("cuda")
    model = Qwen3TTSModel.from_pretrained(args.model or cfg["model"], device_map=DEVICE,
                                          dtype=torch.bfloat16 if cuda else torch.float32,
                                          attn_implementation=args.attn)

    failed = []
    for case, utt in todo:
        path = out_dir / f"{case}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        generation = dict(cfg.get("generation") or {})
        try:
            for attempt in range(args.retries + 1):
                seed = utt.get("seed", cfg["seed"]) + 7919 * attempt
                torch.manual_seed(seed)
                audio, sr = synthesize(model, utt, cfg, generation)
                if not looks_wrong(len(audio) / sr, utt["text"]) or attempt == args.retries:
                    break
                print(f"retry {case}: {len(audio) / sr:.2f}s looks wrong for the text")
        except Exception as err:  # noqa: BLE001 - one bad line must not stop hours of TTS
            failed.append(case)
            print(f"FAILED {case}: {type(err).__name__} {err}")
            continue
        audio = soxr.resample(audio, sr, cfg["sample_rate"], quality="VHQ")
        if not np.any(audio):
            failed.append(case)
            print(f"FAILED {case}: silent take")
            continue
        audio *= cfg["peak"] / np.max(np.abs(audio))
        # Written aside and renamed, so a run killed mid-write never leaves a half take that
        # --skip-existing would then keep.
        partial = path.with_suffix(".partial.wav")
        sf.write(partial, audio, cfg["sample_rate"], subtype="PCM_16")
        partial.replace(path)
        seconds = len(audio) / cfg["sample_rate"]
        flag = "  CHECK: length looks wrong for the text" if looks_wrong(seconds, utt["text"]) else ""
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{digest}  {path}  ({seconds:.2f}s, {utt['voice']}, {utt.get('emotion', '-')}){flag}", flush=True)
    if failed:
        print(f"{len(failed)} takes failed - run again to retry them: {failed[:10]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

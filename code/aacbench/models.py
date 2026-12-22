"""Model registry: models/<name>.yaml says how to serve a model and how to prompt it.

    python -m aacbench.models list
    python -m aacbench.models check <name> [--download]       # exit 0 = weights present, architecture servable
    python -m aacbench.models serve-cmd <name> --gpus 0,1 --port 8811

Engine: vLLM by default; `engine: hf` in the yaml (or ENGINE=hf in the environment) serves the model with plain
transformers instead (aacbench.hf_server: the same OpenAI-compatible API, slower, for models vLLM cannot serve,
e.g. Kimi-Audio and Step-Audio-R1.1). Models behind an API (`backend: gemini_live` / `openai_api`) are not served.
"""
import argparse
import json
import os
import shlex
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent          # code/


def load(name: str) -> dict:
    path = HERE / "models" / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"no models/{name}.yaml (have: {', '.join(names())})")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["name"] = name
    return cfg


def names() -> list:
    return sorted(p.stem for p in (HERE / "models").glob("*.yaml"))


def weights(cfg: dict, download: bool = False):
    """Local folder of the weights (HuggingFace cache, or `local_path`), or None."""
    if cfg.get("local_path"):
        p = Path(cfg["local_path"])
        p = p if p.is_absolute() else HERE / p
        return p if p.exists() else None
    from huggingface_hub import snapshot_download
    try:
        local = Path(snapshot_download(cfg["hf_id"], local_files_only=True))
        if not download or any(local.glob("**/*.safetensors")):
            return local
    except Exception:  # noqa: BLE001 - not in the cache
        if not download:
            return None
    return Path(snapshot_download(cfg["hf_id"], allow_patterns=cfg.get("download_patterns")))


def engine(cfg: dict) -> str:
    return os.environ.get("ENGINE") or cfg.get("engine", "vllm")


def check(cfg: dict, download: bool) -> list:
    if cfg.get("backend") in ("gemini_live", "openai_api"):
        return []                                     # nothing to host
    path = weights(cfg, download)
    if path is None:
        return [f"no weights for {cfg['hf_id']} (add --download)"]
    problems = []
    if not any(path.glob("**/*.safetensors")):
        problems.append(f"{path}: no .safetensors file")
    if engine(cfg) == "hf":
        for repo in (cfg.get("hf") or {}).get("extra_repos") or []:
            if weights({"hf_id": repo}, download) is None:
                problems.append(f"no {repo} (add --download)")
        return problems
    try:
        archs = json.loads((path / "config.json").read_text()).get("architectures") or []
        from vllm.model_executor.models.registry import ModelRegistry
        if archs and not set(archs) & set(ModelRegistry.get_supported_archs()):
            problems.append(f"this vLLM cannot serve {archs} (try ENGINE=hf)")
    except ImportError:
        problems.append("vllm is not installed in this environment")
    except Exception as err:  # noqa: BLE001
        problems.append(f"could not check the architecture: {err}")
    return problems


def serve_cmd(cfg: dict, gpus: str, port: int, vllm_bin: str, host: str = "127.0.0.1", api_servers: int = 1) -> list:
    if engine(cfg) == "hf":                 # GPUs come from CUDA_VISIBLE_DEVICES
        return [sys.executable, "-m", "aacbench.hf_server", "--model", cfg["name"], "--port", str(port), "--host", host]
    path = weights(cfg)
    n = len([g for g in gpus.split(",") if g.strip()])
    args = [vllm_bin, "serve", str(path), "--served-model-name", cfg.get("served_name", cfg["name"]),
            "--port", str(port), "--host", host, "--dtype", cfg.get("dtype", "bfloat16"),
            "--max-model-len", str(cfg.get("max_model_len", 8192)),
            "--gpu-memory-utilization", str(cfg.get("gpu_memory_utilization", 0.9)),
            "--limit-mm-per-prompt", json.dumps(cfg.get("limit_mm", {"audio": 1})),
            "--seed", "0"]
    if api_servers > 1:                     # audio decoding and feature extraction run in the API server
        args += ["--api-server-count", str(api_servers)]
    if n > 1:                               # dp = one replica per GPU, tp = one replica split over the GPUs
        args += ["--data-parallel-size" if cfg.get("parallel", "tp") == "dp" else "--tensor-parallel-size", str(n)]
    for a in cfg.get("vllm_args") or []:
        args.append(str(a).replace("{path}", str(path)).replace("{here}", str(HERE)))
    if cfg.get("vllm_pythonpath"):          # patches loaded by this server only (sitecustomize.py)
        extra = [str(Path(d) if Path(d).is_absolute() else HERE / d) for d in cfg["vllm_pythonpath"]]
        args = ["env", "PYTHONPATH=" + ":".join(extra + [str(HERE)])] + args
    return args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "check", "serve-cmd"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0"))
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--vllm-bin", default=os.environ.get("VLLM_BIN", "vllm"))
    ap.add_argument("--api-servers", type=int, default=1)
    args = ap.parse_args()
    if args.action == "list":
        for n in names():
            cfg = load(n)
            probs = check(cfg, False)
            where = cfg.get("hf_id") or cfg.get("api_model") or cfg.get("base_url") or "-"
            print(f"{n:22s} {where:42s} {'READY' if not probs else 'not ready: ' + '; '.join(probs)}")
        return
    if not args.name:
        ap.error("a model name is needed")
    cfg = load(args.name)
    if args.action == "check":
        probs = check(cfg, args.download)
        if probs:
            print(f"{args.name}: NOT READY\n  - " + "\n  - ".join(probs))
            sys.exit(1)
        print(f"{args.name}: READY")
        return
    print(shlex.join(serve_cmd(cfg, args.gpus, args.port, args.vllm_bin, args.host, args.api_servers)))


if __name__ == "__main__":
    main()

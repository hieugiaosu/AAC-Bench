"""OpenAI-compatible server on plain transformers, for models vLLM cannot serve (or serves wrongly).

    python -m aacbench.hf_server --model kimi-audio-7b --port 8811         # serve.sh does this for engine: hf
    python -m aacbench.hf_server --model kimi-audio-7b --selftest         # processor only: build one real request

Only what aacbench.runner uses: GET /health, GET /v1/models, POST /v1/chat/completions (temperature 0,
max_tokens; audio as an audio_url / input_audio data URI). The answer is always in message.content; a
response_format json_schema or a forced tool is enforced with xgrammar (the tool's parameters are the schema),
so the runner reads it exactly as it reads vLLM's.

GPUs: CUDA_VISIBLE_DEVICES (serve.sh sets it from GPUS). parallel: dp = one replica per GPU, tp = one replica
spread over all of them (device_map auto). Each replica is a thread that takes up to hf.batch_size queued
requests of the same kind (audio or not, schema or not) and generates them together (left padding).

models/<name>.yaml:
    engine: hf                  # serve.sh starts this server instead of vLLM (or ENGINE=hf for any model)
    hf:
      model_class: Qwen2AudioForConditionalGeneration   # default: the first Auto class that loads the config
      batch_size: 8
      trust_remote_code: false
      chat_template: models/templates/x.jinja           # when the repo has none (relative to code/)

Models whose audio no transformers processor handles get an adapter: `hf: {adapter: kimi, ...}` (KimiReplica).
`hf.threads_per_replica` (default 1) runs that many requests at once on each replica (useful for batch-1 adapters).
`hf.extra_repos` are HF repos the model loads by name (downloaded by `models check --download`, i.e. by serve.sh).
"""
import argparse
import asyncio
import base64
import io
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

from aacbench import models

AUTO_CLASSES = ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForSpeechSeq2Seq",
                "AutoModelForCausalLM")
OWNER = "aacbench-hf"


# --- request -> prompt + audio ------------------------------------------------------------------------

def decode_audio(uri: str, sr: int):
    """data URI (wav) -> float32 mono at the processor's sampling rate."""
    import numpy as np
    import soundfile as sf
    data = base64.b64decode(uri.split(",", 1)[1] if uri.startswith("data:") else uri)
    wav, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if rate != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=rate, target_sr=sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def to_hf_messages(messages: list, sr: int) -> tuple:
    """OpenAI chat messages -> (messages in the HF chat-template shape, audio arrays in order)."""
    out, audios = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for part in content or []:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] in ("audio_url", "input_audio"):
                uri = part["audio_url"]["url"] if part["type"] == "audio_url" else part["input_audio"]["data"]
                audios.append(decode_audio(uri, sr))
                parts.append({"type": "audio"})        # the template writes the model's audio placeholder
        out.append({"role": m["role"], "content": parts})
    return out, audios


def schema_of(body: dict):
    if body.get("tools"):
        return body["tools"][0]["function"]["parameters"]
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_schema":
        return rf["json_schema"]["schema"]
    return None


# --- one model replica -----------------------------------------------------------------------------

class Replica:
    def __init__(self, cfg: dict, path: Path, device, load_weights: bool = True):
        import torch
        import transformers
        from transformers import AutoProcessor
        hf = cfg.get("hf") or {}
        trust = hf.get("trust_remote_code", False)
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=trust)
        if hf.get("chat_template"):
            tpl = Path(hf["chat_template"])
            self.processor.chat_template = (tpl if tpl.is_absolute() else models.HERE / tpl).read_text()
        self.tok = getattr(self.processor, "tokenizer", self.processor)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        fe = getattr(self.processor, "feature_extractor", None)
        self.sr = getattr(fe, "sampling_rate", 16000)
        self.audio_kw = hf.get("audio_kwarg", "audio")
        self.model = None
        if not load_weights:
            return
        dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
        kw = {"dtype": dtype, "trust_remote_code": trust,
              "device_map": "auto" if device == "auto" else {"": device}}
        names = [hf["model_class"]] if hf.get("model_class") else AUTO_CLASSES
        err = None
        for name in names:
            try:
                self.model = getattr(transformers, name).from_pretrained(path, **kw).eval()
                break
            except (ValueError, KeyError, AttributeError) as e:     # this Auto class does not know the config
                err = e
        if self.model is None:
            raise SystemExit(f"could not load {path} with {names}: {err}")
        self.dtype = dtype
        self.device = self.model.device
        gen = self.model.generation_config
        eos = gen.eos_token_id if gen.eos_token_id is not None else self.tok.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.compiler, self.grammars = None, {}
        vocab = self.model.config.get_text_config().vocab_size
        try:
            import xgrammar as xgr
            info = xgr.TokenizerInfo.from_huggingface(self.tok, vocab_size=vocab, stop_token_ids=self.eos)
            self.compiler = xgr.GrammarCompiler(info)
        except Exception as e:  # noqa: BLE001 - some tokenizers (tiktoken, custom) have no xgrammar support
            print(f"  xgrammar does not work with this tokenizer ({e}): JSON is asked for in the prompt, not enforced",
                  flush=True)

    def prompt(self, body: dict) -> tuple:
        msgs, audios = to_hf_messages(body["messages"], self.sr)
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return text, audios

    def grammar(self, schema: dict):
        key = json.dumps(schema, sort_keys=True)
        if key not in self.grammars:
            # compact JSON: with free whitespace a weak model can loop on newlines until max_tokens
            self.grammars[key] = self.compiler.compile_json_schema(schema, any_whitespace=False)
        return self.grammars[key]

    def generate(self, bodies: list) -> list:
        import torch
        texts, audios = [], []
        for b in bodies:
            t, a = self.prompt(b)
            texts.append(t)
            audios += a
        # padding for the text only: given as a plain kwarg it also reaches the feature extractor, which then pads
        # the audio to the longest clip instead of its fixed window (AF3's Whisper encoder needs all 3000 frames)
        kw = {"text": texts, "return_tensors": "pt", "text_kwargs": {"padding": True}}
        if audios:
            kw[self.audio_kw] = audios
            kw["sampling_rate"] = self.sr
        inputs = self.processor(**kw)
        inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                  if hasattr(v, "to") else v for k, v in inputs.items()}
        gen = {"max_new_tokens": max(b.get("max_tokens") or 512 for b in bodies), "do_sample": False,
               "eos_token_id": self.eos, "pad_token_id": self.tok.pad_token_id}
        schemas = [schema_of(b) for b in bodies]
        if self.compiler is not None and schemas[0] is not None:
            import xgrammar as xgr
            gen["logits_processor"] = [OnDevice(xgr.contrib.hf.LogitsProcessor([self.grammar(s) for s in schemas]))]
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen)
        out = out[0] if isinstance(out, tuple) else out          # omni models may also return audio
        new = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]


class OnDevice:
    """Run a logits processor with the logits' GPU as the current device. xgrammar's Triton kernel launches on
    the current device, which in a replica thread is cuda:0 unless set - so the replica on cuda:1 failed with
    "Pointer argument cannot be accessed from Triton"; with device_map auto the logits sit on the last GPU."""
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, input_ids, scores):
        import torch
        if scores.is_cuda:
            with torch.cuda.device(scores.device):
                return self.inner(input_ids, scores)
        return self.inner(input_ids, scores)


class KimiReplica:
    """Kimi-Audio through its own kimia_infer package (github.com/MoonshotAI/Kimi-Audio, `hf.kimi_repo`): its audio
    goes in as GLM-4-Voice tokens plus Whisper features, which no transformers processor provides. kimia_infer
    decodes one sequence at a time (batch 1), greedy (temperature 0), text only; it has no logits hook, so JSON is
    asked for in the prompt, not enforced. Kimi has no system turn: the system text opens the user turn."""
    def __init__(self, cfg: dict, path: Path, device):
        import torch
        hf = cfg.get("hf") or {}
        repo = Path(hf.get("kimi_repo", "../Kimi-Audio"))
        repo = repo if repo.is_absolute() else models.HERE / repo
        if not (repo / "kimia_infer").is_dir():
            sys.exit(f"no kimia_infer in {repo} (hf.kimi_repo)")
        sys.path.insert(0, str(repo))
        torch.cuda.set_device(device)            # kimia_infer puts everything on the current device
        import types
        from kimia_infer.api import kimia
        from kimia_infer.api.kimia import KimiAudio
        kimia.tqdm = types.SimpleNamespace(tqdm=lambda it, **_: it)   # no progress bar per generated token
        self.model = KimiAudio(model_path=str(path), load_detokenizer=False)
        # a text-only prompt: kimia_infer passes whisper features as [] and the model indexes [0] unless it is None
        forward = self.model.alm.forward

        def text_safe_forward(*args, whisper_input_feature=None, **kwargs):
            if isinstance(whisper_input_feature, list) and not whisper_input_feature:
                whisper_input_feature = None
            return forward(*args, whisper_input_feature=whisper_input_feature, **kwargs)
        self.model.alm.forward = text_safe_forward
        self.device = torch.device(device)
        self.tmp = models.HERE / ".cache" / "kimi_audio_tmp"   # kimia_infer reads audio from a file path
        self.tmp.mkdir(parents=True, exist_ok=True)

    def chats(self, body: dict) -> tuple:
        chats, files = [], []
        for m in body["messages"]:
            role = "assistant" if m["role"] == "assistant" else "user"
            parts = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"] or []
            for part in parts:
                if part["type"] == "text":
                    chats.append({"role": role, "message_type": "text", "content": part["text"]})
                elif part["type"] in ("audio_url", "input_audio"):
                    uri = part["audio_url"]["url"] if part["type"] == "audio_url" else part["input_audio"]["data"]
                    f = self.tmp / f"{threading.get_ident()}_{time.time_ns()}.wav"
                    f.write_bytes(base64.b64decode(uri.split(",", 1)[1] if uri.startswith("data:") else uri))
                    files.append(f)
                    chats.append({"role": role, "message_type": "audio", "content": str(f)})
        return chats, files

    def generate(self, bodies: list) -> list:
        out = []
        for b in bodies:
            chats, files = self.chats(b)
            try:
                _, text = self.model.generate(chats, output_type="text", text_temperature=0.0, audio_temperature=0.0,
                                              max_new_tokens=b.get("max_tokens") or 512)
            finally:
                for f in files:
                    f.unlink(missing_ok=True)
            out.append(text.strip())
        return out


class StepAudioReplica:
    """Step-Audio-R1.1 (StepAudio2ForCausalLM, remote code; StepFun's own vLLM is the only other way to serve it).
    Its forward keeps no KV cache, so generate() would run the whole prompt again for every token - fatal for a
    reasoning model. Generation here is its own loop instead: the audio (log-mel -> encoder -> adapter, the remote
    code's functions) goes in once at prefill, right after <audio_start>, over as many <audio_patch> tokens as the
    remote code's compute_token_num gives; then the Qwen2 decoder with a KV cache, greedy, batched (left padding).
    One model spread over the visible GPUs (parallel: tp -> device_map auto). hf.think: false closes the <think>
    block at once (no reasoning: much faster, a different setting - report it as such)."""
    batched = True
    AUDIO_START, PAD_ID = 151688, 151643
    STOP = (151665, 151643)                  # <|EOT|>, <|endoftext|>

    def __init__(self, cfg: dict, path: Path, device):
        import jinja2
        import torch
        import transformers
        hf = cfg.get("hf") or {}
        self.tok = transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, dtype=torch.bfloat16,
            device_map="auto" if device == "auto" else {"": device}).eval()
        self.code = sys.modules[type(self.model).__module__]      # log_mel_spectrogram, compute_token_num
        tpl = Path(hf.get("chat_template", "models/templates/step_audio_r1.jinja"))
        self.template = jinja2.Environment().from_string((tpl if tpl.is_absolute() else models.HERE / tpl).read_text())
        self.think = hf.get("think", True)
        self.embed = self.model.model.embed_tokens
        self.device = self.embed.weight.device

    def prompt(self, body: dict) -> tuple:
        msgs, audios = to_hf_messages(body["messages"], 16000)
        text = self.template.render(messages=msgs, add_generation_prompt=True, tools=None)
        mels = [self.code.log_mel_spectrogram(a, n_mels=128) for a in audios]        # [128, T] each
        pieces = text.split("<audio_patch>")
        assert len(pieces) == len(mels) + 1, "one <audio_patch> per audio"
        text = pieces[0] + "".join("<audio_start>" + "<audio_patch>" * self.code.compute_token_num(m.shape[1])
                                   + "<audio_end>" + rest for m, rest in zip(mels, pieces[1:]))
        if not self.think:
            text += "</think>\n"
        return text, mels

    def generate(self, bodies: list) -> list:
        import torch
        from transformers.cache_utils import DynamicCache
        prompts = [self.prompt(b) for b in bodies]
        ids = [self.tok(t, add_special_tokens=False)["input_ids"] for t, _ in prompts]
        width = max(map(len, ids))
        input_ids = torch.tensor([[self.PAD_ID] * (width - len(i)) + i for i in ids], device=self.device)
        mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids], device=self.device)
        with torch.inference_mode():
            h = self.embed(input_ids)
            mels = [m for _, ms in prompts for m in ms]
            if mels:                          # the remote forward's own insertion, done once
                enc_dev = next(self.model.encoder.parameters()).device
                lens = torch.tensor([m.shape[1] for m in mels], device=enc_dev)
                wavs = torch.zeros(len(mels), 128, int(lens.max()), device=enc_dev, dtype=torch.bfloat16)
                for k, m in enumerate(mels):
                    wavs[k, :, :m.shape[1]] = m.to(enc_dev, torch.bfloat16)
                out, feat_lens = self.model.encoder(wavs, lens)
                out = self.model.adapter(out).to(h.device, h.dtype)
                feat_lens = (feat_lens - 1) // 2 + 1
                for k, (row, col) in enumerate(torch.nonzero(input_ids == self.AUDIO_START).tolist()):
                    n = int(feat_lens[k])
                    h[row, col + 1:col + 1 + n] = out[k, :n]
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            cache = DynamicCache()
            max_new = max(b.get("max_tokens") or 512 for b in bodies)
            done = torch.zeros(len(bodies), dtype=torch.bool, device=self.device)
            new = []
            for step in range(max_new):
                o = self.model.model(inputs_embeds=h, attention_mask=mask, position_ids=pos, past_key_values=cache,
                                     use_cache=True)
                cache = o.past_key_values
                nxt = self.model.lm_head(o.last_hidden_state[:, -1]).argmax(-1).to(self.device)
                nxt = torch.where(done, torch.full_like(nxt, self.PAD_ID), nxt)
                new.append(nxt)
                done |= (nxt == self.STOP[0]) | (nxt == self.STOP[1])
                if bool(done.all()):
                    break
                h = self.embed(nxt[:, None])
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                pos = pos[:, -1:] + 1
        gen = torch.stack(new, 1).tolist() if new else [[] for _ in bodies]
        out_text = []
        for row in gen:
            cut = next((j for j, t in enumerate(row) if t in self.STOP), len(row))
            out_text.append(self.tok.decode(row[:cut], skip_special_tokens=False).strip())
        return out_text


ADAPTERS = {"kimi": KimiReplica, "step_audio": StepAudioReplica}


# --- batching over replicas ------------------------------------------------------------------------

class Batcher:
    """Queued requests grouped by kind; a replica takes the oldest group's head, up to batch_size of it."""
    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.groups = {}
        self.cond = threading.Condition()

    @staticmethod
    def kind(body: dict) -> tuple:
        has_audio = any(isinstance(m.get("content"), list) and any(p["type"] != "text" for p in m["content"])
                        for m in body["messages"])
        return has_audio, schema_of(body) is not None

    def put(self, body: dict, done) -> None:
        with self.cond:
            self.groups.setdefault(self.kind(body), []).append((time.time(), body, done))
            self.cond.notify()

    def take(self) -> list:
        with self.cond:
            while not any(self.groups.values()):
                self.cond.wait()
            key = min((k for k, v in self.groups.items() if v), key=lambda k: self.groups[k][0][0])
            batch, self.groups[key] = self.groups[key][:self.batch_size], self.groups[key][self.batch_size:]
            return batch


def worker(rep: Replica, batcher: Batcher) -> None:
    import torch
    if rep.device.type == "cuda":           # a new thread starts on cuda:0 whatever the replica's GPU is
        torch.cuda.set_device(rep.device)
    while True:
        batch = batcher.take()
        try:
            texts = rep.generate([b for _, b, _ in batch])
            for (_, _, done), text in zip(batch, texts):
                done(text, None)
        except Exception as e:  # noqa: BLE001 - the whole batch fails; the runner asks again
            traceback.print_exc()
            for _, _, done in batch:
                done(None, f"{type(e).__name__}: {e}")


# --- HTTP ------------------------------------------------------------------------------------------

def serve(cfg: dict, path: Path, port: int, host: str) -> None:
    import torch
    from aiohttp import web
    n = torch.cuda.device_count()
    if n == 0:
        sys.exit("no GPU visible (CUDA_VISIBLE_DEVICES)")
    devices = [f"cuda:{i}" for i in range(n)] if cfg.get("parallel", "dp") == "dp" else ["auto"]
    hf = cfg.get("hf") or {}
    adapter = ADAPTERS.get(hf.get("adapter"))
    batched = adapter is None or getattr(adapter, "batched", False)
    batcher = Batcher(int(hf.get("batch_size", 8)) if batched else 1)
    # CUDA_VISIBLE_DEVICES=2,5 (GPUS) renumbers those cards as cuda:0, cuda:1: show the physical ones too
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    for d in devices:
        idx = int(d.split(":")[1]) if d.startswith("cuda:") else None
        phys = f" (GPU {visible[idx]})" if idx is not None and idx < len(visible) else (f" (GPU {','.join(visible)})" if visible else "")
        print(f"=== loading {cfg['name']} on {d}{phys}", flush=True)
        rep = adapter(cfg, path, d) if adapter else Replica(cfg, path, d)
        # several threads on one replica: while one waits on Python / a CPU-GPU sync, another keeps the GPU busy
        # (kimia_infer decodes one token of one request per step); the weights are shared, each request adds its KV cache
        for _ in range(int(hf.get("threads_per_replica", 1))):
            threading.Thread(target=worker, args=(rep, batcher), daemon=True).start()
    name = cfg.get("served_name", cfg["name"])

    async def health(_):
        return web.Response(text="ok")

    async def list_models(_):
        return web.json_response({"object": "list", "data": [{"id": name, "object": "model", "owned_by": OWNER}]})

    async def chat(request):
        body = await request.json()
        loop = asyncio.get_running_loop()
        fut = loop.create_future()

        def done(text, err):
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result((text, err)))
        batcher.put(body, done)
        text, err = await fut
        if err:
            return web.json_response({"error": {"message": err, "type": "InternalError", "code": 500}}, status=500)
        return web.json_response({"id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion", "model": name,
                                  "choices": [{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": text}}]})

    app = web.Application(client_max_size=64 * 1024 ** 2)
    app.add_routes([web.get("/health", health), web.get("/v1/models", list_models),
                    web.post("/v1/chat/completions", chat)])
    print(f"=== {len(devices)} replicas x {hf.get('threads_per_replica', 1)} threads x batch {batcher.batch_size}; Application startup complete (http://{host}:{port})",
          flush=True)
    web.run_app(app, host=host, port=port, print=None)


def selftest(cfg: dict, path: Path) -> None:
    """Processor only (no weights): build the prompt and the inputs of one real benchmark request."""
    from aacbench import data, prompts, runner
    rep = Replica(cfg, path, "cpu", load_weights=False)
    meta = Path(os.environ.get("META", models.HERE.parent / "data/metadata.jsonl"))
    item = data.load(str(meta))[0]
    task = {"id": "t", "task": "policy", "sample_id": item["sample_id"], "condition": "full"}
    body, _ = runner.payload(task, item, {}, {**cfg, "served_name": "x"}, runner.Audio())
    text, audios = rep.prompt(body)
    kw = {"text": [text], "return_tensors": "pt", "text_kwargs": {"padding": True}, rep.audio_kw: audios,
          "sampling_rate": rep.sr}
    inputs = rep.processor(**kw)
    print(text[:600], "\n...\n", text[-300:])
    print({k: tuple(v.shape) for k, v in inputs.items() if hasattr(v, "shape")}, f"{len(audios)} audio @ {rep.sr} Hz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name of models/<name>.yaml")
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--selftest", action="store_true", help="build one request with the processor, no weights")
    args = ap.parse_args()
    cfg = models.load(args.model)
    path = models.weights(cfg)
    if path is None:
        sys.exit(f"no weights for {cfg.get('hf_id')} (python -m aacbench.models check NAME --download)")
    if args.selftest:
        return selftest(cfg, path)
    serve(cfg, path, args.port, args.host)


if __name__ == "__main__":
    main()

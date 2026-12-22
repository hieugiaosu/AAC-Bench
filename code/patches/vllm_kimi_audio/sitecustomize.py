"""vLLM patch for Kimi-Audio, loaded only by the Kimi server (models/kimi-audio-7b.yaml > vllm_pythonpath).

vLLM 0.18's KimiAudioForConditionalGeneration assumes the Whisper features of every audio in a batch stack into
one 3-D tensor; clips of different lengths arrive as a list instead, and _process_audio_input fails on
`input_features.dim()` ("'list' object has no attribute 'dim'"), which kills the engine. Here a list is encoded
one audio at a time with the original code (a single clip is always a proper tensor) and the embeddings are
concatenated in order. Nothing else changes; a version without the bug is left alone (tensor input).
Python runs sitecustomize at start-up in every process, the spawned vLLM workers included.
"""
import importlib.abc
import importlib.util
import sys

TARGET = "vllm.model_executor.models.kimi_audio"


def _patch(module) -> None:
    cls = getattr(module, "KimiAudioForConditionalGeneration", None)
    if cls is None or getattr(cls.embed_multimodal, "_aac_patched", False):
        return
    original = cls.embed_multimodal

    def embed_multimodal(self, **kwargs):
        feats = kwargs.get("whisper_input_features")
        if not isinstance(feats, (list, tuple)):
            return original(self, **kwargs)
        out = []
        for i, f in enumerate(feats):
            one = {k: (v[i] if isinstance(v, (list, tuple)) and len(v) == len(feats) else v) for k, v in kwargs.items()}
            one["whisper_input_features"] = f.unsqueeze(0) if f.dim() == 2 else f
            out.extend(original(self, **one))
        return out

    embed_multimodal._aac_patched = True
    cls.embed_multimodal = embed_multimodal


class _PatchOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)
        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, _PatchOnImport())

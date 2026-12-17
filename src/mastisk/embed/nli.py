"""NLI cross-encoder (DeBERTa-v3-xsmall, ONNX int8, ~90 MB, CPU).

Given (premise, hypothesis) it returns P(contradiction), P(entailment), P(neutral). The brain uses it to
notice when a new fact contradicts or restates an old one, without calling an LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from mastisk.config import NLIConfig
from mastisk.embed.lazy import LazyModel


@dataclass(frozen=True)
class NLIResult:
    contradiction: float
    entailment: float
    neutral: float

    @property
    def label(self) -> str:
        return max((("contradiction", self.contradiction), ("entailment", self.entailment),
                    ("neutral", self.neutral)), key=lambda x: x[1])[0]


class NLIModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIResult]: ...


class _OnnxNLI:
    def __init__(self, cfg: NLIConfig, cache_dir: Path):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        cache = str(cache_dir / "nli")
        model_path = hf_hub_download(cfg.model, cfg.onnx_file, cache_dir=cache)
        tok_path = hf_hub_download(cfg.model, "tokenizer.json", cache_dir=cache)
        conf = json.loads(Path(hf_hub_download(cfg.model, "config.json", cache_dir=cache)).read_text())
        id2label = {int(k): v.lower() for k, v in conf.get("id2label", {}).items()}
        self._idx = {lab: i for i, lab in id2label.items()}
        if not {"contradiction", "entailment", "neutral"} <= set(self._idx):
            raise ValueError(f"unexpected NLI labels: {id2label}")
        self._tok = Tokenizer.from_file(tok_path)
        self._tok.enable_truncation(max_length=cfg.max_length)
        self._tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIResult]:
        if not pairs:
            return []
        enc = self._tok.encode_batch(pairs)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        logits = self._sess.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return [NLIResult(float(p[self._idx["contradiction"]]), float(p[self._idx["entailment"]]),
                          float(p[self._idx["neutral"]])) for p in probs]


class LazyNLI:
    """Loaded on first use, unloaded after ``idle_unload_s`` without use."""

    def __init__(self, cfg: NLIConfig, cache_dir: Path):
        self.cfg = cfg
        self._lazy: LazyModel[_OnnxNLI] = LazyModel("NLI model", lambda: _OnnxNLI(cfg, cache_dir), cfg.idle_unload_s)

    @property
    def available(self) -> bool:
        return self._lazy.failed is None

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIResult]:
        model = self._lazy.get()
        return model.predict(pairs) if model else []

    def relation(self, old: str, new: str) -> tuple[str, float]:
        """Classify how NEW relates to OLD: 'same', 'contradiction', or 'unrelated' (with confidence).

        'same' needs entailment in both directions; contradiction is checked both ways and the max taken.
        Returns ('unknown', 0) if the model is unavailable.
        """
        res = self.predict([(old, new), (new, old)])
        if len(res) != 2:
            return "unknown", 0.0
        fwd, bwd = res
        contra = max(fwd.contradiction, bwd.contradiction)
        if contra >= self.cfg.contradiction_threshold:
            return "contradiction", contra
        same = min(fwd.entailment, bwd.entailment)
        if same >= self.cfg.entailment_threshold:
            return "same", same
        return "unrelated", max(fwd.neutral, bwd.neutral)

    def unload(self) -> bool:
        return self._lazy.unload()

    def maybe_unload(self) -> bool:
        return self._lazy.maybe_unload()


def make_nli(cfg: NLIConfig, cache_dir: Path) -> LazyNLI | None:
    return LazyNLI(cfg, cache_dir) if cfg.enabled else None

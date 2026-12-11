"""BioClinicalBERT wrapper (System Specification Section 4, Section 10). , open access, 768-dim.

Pooling method (attention-mask-weighted mean over the last hidden state) is a documented,
reasonable default, NOT a System Specification -frozen decision -- Section 4 specifies only "768-dim
(standard BERT-base)" and is silent on pooling. Mean-pooling is used here rather than the
[CLS]-token pooler output because the pooler is trained for BERT's next-sentence-prediction
objective, not general sentence similarity, and mean-pooling over an untuned BERT-family model is
the standard, better-evidenced choice for producing usable sentence embeddings without any
fine-tuning (which System Specification forbids here: this encoder is frozen). This is flagged explicitly
(also in the Phase 3 report) since it is a real design choice System Specification doesn't pin down, not an
arbitrary implementation detail to bury silently.

encode_texts() (tokenize + forward) is the production entrypoint; forward() takes already
-tokenized (input_ids, attention_mask) tensors specifically so the pooling logic is unit-testable
with synthetic tensors, without needing a real tokenizer or downloaded weights.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.utils.config import load_config


class BioClinicalBERTEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, tokenizer=None, output_dim: int = 768):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.output_dim = output_dim

    @torch.no_grad()
    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """(batch, seq_len) input_ids/attention_mask -> (batch, output_dim) mean-pooled embedding."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # (batch, seq_len, hidden)

        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1e-9)
        return summed / counts

    def encode_texts(self, texts: List[str], device: Optional[torch.device] = None, max_length: int = 128) -> Tensor:
        if self.tokenizer is None:
            raise RuntimeError(
                "encode_texts() requires a tokenizer; construct via "
                "BioClinicalBERTEncoder.from_pretrained(), or call forward() directly with "
                "pre-tokenized tensors."
            )
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}
        return self.forward(encoded["input_ids"], encoded["attention_mask"])

    @classmethod
    def from_pretrained(cls, architecture_config: Optional[dict] = None) -> "BioClinicalBERTEncoder":
        if architecture_config is None:
            architecture_config = load_config("architecture")
        text_cfg = architecture_config["text_encoder"]
        huggingface_id = text_cfg["huggingface_id"]

        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers is required to load the real BioClinicalBERT backbone "
                "(`pip install transformers`)."
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(huggingface_id)
            backbone = AutoModel.from_pretrained(huggingface_id)
        except Exception as exc:
            raise RuntimeError(
                f"failed to load {huggingface_id} from HuggingFace. This model is OPEN access "
                "(System Specification Section 10) -- this is likely a network issue, not an auth issue. "
                f"Original error: {exc}"
            ) from exc

        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        return cls(backbone=backbone, tokenizer=tokenizer, output_dim=text_cfg["output_dim"])

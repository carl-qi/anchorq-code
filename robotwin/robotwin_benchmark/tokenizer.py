"""Public PaliGemma SentencePiece tokenizer adapter."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

PALIGEMMA_TOKENIZER_CONTRACT = (257152, 0, 2, 1)
# Where the runtime image installs the tokenizer (runtime/prepare_tokenizer.py).
DEFAULT_TOKENIZER_PATH = Path("/opt/robotwin/.benchmark/paligemma_tokenizer.model")
TOKENIZER_PATH_ENV = "PALIGEMMA_TOKENIZER_PATH"


def default_tokenizer_path() -> Path:
    """Return ``$PALIGEMMA_TOKENIZER_PATH`` if set, else the runtime-image path.

    Every policy load (evaluation, both trainers and checkpoint evaluation)
    resolves the tokenizer through this function, so a run outside the Docker
    image only has to export the variable. The file is still checked against
    the size and SHA-256 pinned in ``runtime/runtime.lock.yaml``.
    """
    value = os.environ.get(TOKENIZER_PATH_ENV, "").strip()
    return Path(value).expanduser() if value else DEFAULT_TOKENIZER_PATH


class PaliGemmaSentencePieceTokenizer:
    """Minimal Hugging Face-compatible wrapper around OpenPI's tokenizer model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        processor: Any | None = None,
    ):
        if processor is None:
            if model_path is None:
                raise ValueError("model_path is required when processor is not provided")
            try:
                import sentencepiece as spm
            except ImportError as exc:
                raise RuntimeError("sentencepiece is required for PaliGemma tokenization") from exc
            processor = spm.SentencePieceProcessor(model_file=str(Path(model_path)))

        self._processor = processor
        self.vocab_size = int(processor.vocab_size())
        self.pad_token_id = int(processor.pad_id())
        self.bos_token_id = int(processor.bos_id())
        self.eos_token_id = int(processor.eos_id())
        contract = (
            self.vocab_size,
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
        )
        if contract != PALIGEMMA_TOKENIZER_CONTRACT:
            raise ValueError(f"Unexpected PaliGemma tokenizer contract: {contract}")

    def encode_batch(
        self,
        text: str | Sequence[str],
        *,
        max_length: int,
        truncation: bool,
        padding: str,
        padding_side: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(text, str):
            texts = [text]
        elif isinstance(text, Sequence) and text and all(isinstance(item, str) for item in text):
            texts = list(text)
        else:
            raise TypeError("text must be a string or a non-empty sequence of strings")
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if padding != "max_length":
            raise ValueError("Only padding='max_length' is supported")
        if padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'")

        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for item in texts:
            token_ids = [self.bos_token_id, *self._processor.encode(item, out_type=int)]
            if len(token_ids) > max_length:
                if not truncation:
                    raise ValueError(f"Token sequence length {len(token_ids)} exceeds max_length={max_length}")
                token_ids = token_ids[:max_length]

            pad_count = max_length - len(token_ids)
            padding_ids = [self.pad_token_id] * pad_count
            token_mask = [1] * len(token_ids)
            padding_mask = [0] * pad_count
            if padding_side == "right":
                rows.append(token_ids + padding_ids)
                masks.append(token_mask + padding_mask)
            else:
                rows.append(padding_ids + token_ids)
                masks.append(padding_mask + token_mask)

        return np.asarray(rows, dtype=np.int64), np.asarray(masks, dtype=np.int64)

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        max_length: int,
        truncation: bool,
        padding: str,
        padding_side: str,
        return_tensors: str,
    ) -> dict[str, Any]:
        if return_tensors != "pt":
            raise ValueError("Only return_tensors='pt' is supported")
        input_ids, attention_mask = self.encode_batch(
            text,
            max_length=max_length,
            truncation=truncation,
            padding=padding,
            padding_side=padding_side,
        )
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for policy tokenization") from exc
        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention_mask),
        }

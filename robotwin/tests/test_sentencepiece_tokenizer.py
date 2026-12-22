from pathlib import Path

import numpy as np
import pytest

from robotwin_benchmark.tokenizer import (
    DEFAULT_TOKENIZER_PATH,
    TOKENIZER_PATH_ENV,
    PaliGemmaSentencePieceTokenizer,
    default_tokenizer_path,
)


def test_tokenizer_path_defaults_to_the_runtime_image(monkeypatch) -> None:
    monkeypatch.delenv(TOKENIZER_PATH_ENV, raising=False)
    assert default_tokenizer_path() == DEFAULT_TOKENIZER_PATH

    monkeypatch.setenv(TOKENIZER_PATH_ENV, "   ")
    assert default_tokenizer_path() == DEFAULT_TOKENIZER_PATH


def test_tokenizer_path_honours_the_environment(monkeypatch, tmp_path) -> None:
    model = tmp_path / "paligemma_tokenizer.model"
    monkeypatch.setenv(TOKENIZER_PATH_ENV, str(model))
    assert default_tokenizer_path() == model

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(TOKENIZER_PATH_ENV, "~/paligemma_tokenizer.model")
    assert default_tokenizer_path() == Path(tmp_path) / "paligemma_tokenizer.model"


class FakeSentencePiece:
    def vocab_size(self) -> int:
        return 257152

    def pad_id(self) -> int:
        return 0

    def bos_id(self) -> int:
        return 2

    def eos_id(self) -> int:
        return 1

    def encode(self, text: str, out_type: type[int]) -> list[int]:
        assert out_type is int
        return {
            "short": [10, 11],
            "long": [20, 21, 22, 23],
        }[text]


def test_sentencepiece_batch_adds_bos_truncates_and_pads() -> None:
    tokenizer = PaliGemmaSentencePieceTokenizer(processor=FakeSentencePiece())

    token_ids, attention_mask = tokenizer.encode_batch(
        ["short", "long"],
        max_length=4,
        truncation=True,
        padding="max_length",
        padding_side="right",
    )

    np.testing.assert_array_equal(
        token_ids,
        np.asarray([[2, 10, 11, 0], [2, 20, 21, 22]], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        attention_mask,
        np.asarray([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int64),
    )


def test_sentencepiece_batch_rejects_untruncated_overflow() -> None:
    tokenizer = PaliGemmaSentencePieceTokenizer(processor=FakeSentencePiece())

    with pytest.raises(ValueError, match="exceeds max_length"):
        tokenizer.encode_batch(
            "long",
            max_length=4,
            truncation=False,
            padding="max_length",
            padding_side="right",
        )

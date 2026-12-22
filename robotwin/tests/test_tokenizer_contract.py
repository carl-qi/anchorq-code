from pathlib import Path

from robotwin_benchmark.metadata import load_runtime_lock, tokenizer_from_lock

ROOT = Path(__file__).resolve().parents[1]


def test_public_tokenizer_is_fully_pinned() -> None:
    tokenizer = tokenizer_from_lock(load_runtime_lock(ROOT / "runtime" / "runtime.lock.yaml"))

    assert tokenizer["source_url"] == "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
    assert tokenizer["file"]["name"] == "paligemma_tokenizer.model"
    assert tokenizer["file"]["size"] == 4264023
    assert len(tokenizer["file"]["sha256"]) == 64

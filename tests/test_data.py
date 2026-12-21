import json
from hashlib import sha256

import pytest
import torch

from microlm.data import load_data, prepare


def stories(path, items):
    path.write_text("".join(json.dumps({"text": s}) + "\n" for s in items), encoding="utf-8")
    return path


def build(root, train, val, *, name="cache", context=3, vocab=259):
    return prepare(
        stories(root / "train.jsonl", train), stories(root / "val.jsonl", val),
        root / name, source="fixture", revision="v1", context_length=context,
        vocab_size=vocab,
    )


def test_dedup_before_fitting_and_validation_independence(tmp_path):
    # A composed/decomposed spelling exercises normalized story identity.
    train = ["the red kite", "the red kite", "cafe\u0301"]
    first = build(tmp_path, train, ["café", "unique validation " * 4], vocab=320)
    second = build(tmp_path, ["the red kite"], ["completely different " * 4],
                   name="other", vocab=320)
    manifest = json.loads((tmp_path / "cache/manifest.json").read_text())
    assert manifest["train"]["story_hashes"] == [sha256(b"the red kite").hexdigest()]
    assert manifest["train"]["excluded_duplicates"] == 2
    assert set(manifest["train"]["story_hashes"]).isdisjoint(manifest["val"]["story_hashes"])
    assert (tmp_path / "cache/tokenizer.json").read_bytes() == (tmp_path / "other/tokenizer.json").read_bytes()
    assert torch.equal(first.train, second.train)
    assert first.fingerprint != second.fingerprint
    assert 259 <= first.vocab_size < 320


def test_packed_windows_count_each_target_once_and_drop_tail(tmp_path):
    data = build(tmp_path, ["ab", "cd"], ["xyz"])
    # No merges at 259. Two 4-token stories yield seven targets, six retained.
    a, b, c, d = data.tokenizer.encode("abcd").ids
    assert data.train.tolist() == [[data.bos_id, a, b, data.eos_id],
                                   [data.eos_id, data.bos_id, c, d]]
    assert data.train[:, 1:].flatten().tolist() == [a, b, data.eos_id, data.bos_id, c, d]
    manifest = json.loads((tmp_path / "cache/manifest.json").read_text())
    assert manifest["train"]["dropped_tokens"] == 1
    assert data.val.tolist() == [[data.bos_id, *data.tokenizer.encode("xyz").ids]]


def test_cache_round_trip_and_integrity(tmp_path):
    cache = tmp_path / "cache"
    first = build(tmp_path, ["A tiny story."], ["A second story."])
    loaded = load_data(cache)
    assert (loaded.bos_id, loaded.eos_id, loaded.unk_id) == (0, 1, 2)
    assert loaded.fingerprint == first.fingerprint
    assert torch.equal(first.train, loaded.train) and torch.equal(first.val, loaded.val)
    assert loaded.train.dtype == torch.long and loaded.train.device.type == "cpu"
    unseen = "  λ🌱\n"
    assert loaded.tokenizer.decode(loaded.tokenizer.encode(unseen).ids) == unseen
    for name in ("train.bin", "val.bin", "tokenizer.json"):
        path = cache / name
        original = path.read_bytes()
        path.write_bytes(original + b"!")
        with pytest.raises(ValueError, match="checksum"):
            load_data(cache)
        path.write_bytes(original)


@pytest.mark.parametrize("train", [["same"], [""], ["a<eos>b"], ["x"]])
def test_reject_overlap_empty_reserved_or_too_short(tmp_path, train):
    with pytest.raises(ValueError):
        build(tmp_path, train, ["same"])
    assert not (tmp_path / "cache").exists()

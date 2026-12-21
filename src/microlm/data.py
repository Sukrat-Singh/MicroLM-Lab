"""Prepare local JSONL exports of fixed official splits. No network access.

Use the first 20,000 train and 2,000 validation rows before exclusions.
Canonicalize Unicode to NFC, preserving whitespace and case. Keep the first
copy in each split and give validation priority on exact normalized matches.
Each split has its own BOS/story/EOS stream, allowing attention across stories.
"""

import argparse
from array import array
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unicodedata

import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch


SPECIAL = ["<bos>", "<eos>", "<unk>"]
LIMITS = {"val": 2_000, "train": 20_000}


@dataclass(frozen=True)
class PreparedData:
    train: torch.Tensor
    val: torch.Tensor
    vocab_size: int
    fingerprint: str
    tokenizer: Tokenizer
    bos_id: int
    eos_id: int
    unk_id: int


def _stories(path, limit, seen):
    texts, hashes = [], []
    prefix_hash = sha256()
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(islice(stream, limit), 1):
            prefix_hash.update(line)
            row = json.loads(line)
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip() or any(t in text for t in SPECIAL):
                raise ValueError(f"{path}:{count}: expected nonempty text without reserved tokens")
            text = unicodedata.normalize("NFC", text)
            digest = sha256(text.encode()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                texts.append(text)
                hashes.append(digest)
    if not texts:
        raise ValueError(f"{path}: no stories remain after deduplication")
    return texts, {
        "input_prefix_sha256": prefix_hash.hexdigest(), "rows_read": count,
        "excluded_duplicates": count - len(texts), "stories": len(texts),
        "story_hashes": hashes,
    }


def _fit(train, vocab_size):
    # The initial byte alphabet is fixed, so unseen validation bytes round-trip.
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL[2]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(train, trainer=trainer)
    return tokenizer


def prepare(train_path: Path, val_path: Path, directory: Path, *, source: str,
            revision: str, context_length: int = 128, vocab_size: int = 2048) -> PreparedData:
    """Call with trusted source and immutable revision labels, never credentials."""
    if not source.strip() or not revision.strip() or revision.strip() in {"main", "master", "latest"}:
        raise ValueError("provide a source and fixed revision")
    if type(context_length) is not int or not 1 <= context_length <= 128:
        raise ValueError("context_length must be between 1 and 128")
    if type(vocab_size) is not int or not 259 <= vocab_size <= 2048:
        raise ValueError("byte-level vocabulary requires 259 to 2048 entries")

    if directory.exists():
        raise FileExistsError(directory)

    seen = set()
    val, val_info = _stories(val_path, LIMITS["val"], seen)
    train, train_info = _stories(train_path, LIMITS["train"], seen)
    tokenizer = _fit(train, vocab_size)
    manifest = {
        "source": source, "revision": revision, "context_length": context_length,
        "selection": "first rows, NFC, deduplicate val before train",
        "limits": LIMITS, "train": train_info, "val": val_info,
        "tokenizers_version": tokenizers.__version__, "target_vocab_size": vocab_size,
        "vocab_size": tokenizer.get_vocab_size(), "special_tokens": SPECIAL,
        "packing": "BOS/story/EOS, stride T, little-endian int16",
    }
    # Publish only a complete cache, so failed preparations can be retried.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp)
        tok_path = stage / "tokenizer.json"
        tokenizer.save(str(tok_path))
        manifest["tokenizer_sha256"] = sha256(tok_path.read_bytes()).hexdigest()
        for split, texts in (("train", train), ("val", val)):
            ids = array("h")
            for story in texts:
                ids.append(tokenizer.token_to_id(SPECIAL[0]))
                ids.extend(tokenizer.encode(story).ids)
                ids.append(tokenizer.token_to_id(SPECIAL[1]))
            # The first token serves as context. Every subsequent token is a target.
            windows, dropped = divmod(len(ids) - 1, context_length)
            if not windows:
                raise ValueError(f"{split} needs at least context_length + 1 tokens")
            if sys.byteorder == "big":
                ids.byteswap()
            payload = ids.tobytes()
            (stage / f"{split}.bin").write_bytes(payload)
            manifest[split].update(tokens=len(ids), windows=windows, dropped_tokens=dropped,
                                   sha256=sha256(payload).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        stage.rename(directory)
    return load_data(directory)


def load_data(directory: Path) -> PreparedData:
    """Verify cached artifacts before exposing [N, T+1] CPU windows."""
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    length = manifest["context_length"]
    vocab_size = manifest["vocab_size"]
    if not 1 <= length <= 128 or not 259 <= vocab_size <= manifest["target_vocab_size"] <= 2048:
        raise ValueError("invalid cache dimensions")
    if not set(manifest["train"]["story_hashes"]).isdisjoint(manifest["val"]["story_hashes"]):
        raise ValueError("cache contains overlapping splits")

    def checked(name, digest):
        payload = (directory / name).read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {name}")
        return payload

    tokenizer = Tokenizer.from_str(checked("tokenizer.json", manifest["tokenizer_sha256"]).decode())
    special_ids = [tokenizer.token_to_id(t) for t in SPECIAL]
    if special_ids != [0, 1, 2] or tokenizer.get_vocab_size() != vocab_size:
        raise ValueError("unexpected special IDs or vocabulary size")

    def windows(split):
        info = manifest[split]
        ids = array("h", checked(f"{split}.bin", info["sha256"]))
        if sys.byteorder == "big":
            ids.byteswap()
        count, dropped = divmod(len(ids) - 1, length)
        if count < 1 or (len(ids), count, dropped) != (info["tokens"], info["windows"], info["dropped_tokens"]):
            raise ValueError(f"inconsistent {split} token counts")
        stream = torch.frombuffer(ids, dtype=torch.int16).long()
        if stream.min() < 0 or stream.max() >= vocab_size:
            raise ValueError(f"invalid {split} token IDs")
        # Overlap by one token, preserving the next-token target at each join.
        return stream.unfold(0, length + 1, length)

    return PreparedData(windows("train"), windows("val"), vocab_size,
                        sha256(raw).hexdigest(), tokenizer, *special_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train", "val", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=2048)
    args = parser.parse_args()
    data = prepare(args.train, args.val, args.output, source=args.source, revision=args.revision,
                   context_length=args.context_length, vocab_size=args.vocab_size)
    print(json.dumps({"fingerprint": data.fingerprint, "vocab_size": data.vocab_size,
                      "train_windows": len(data.train), "val_windows": len(data.val)}))

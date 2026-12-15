"""
data.py: one dataset, one tokenizer, one data order, shared by every model.

Prepare once (downloads ~2.2 GB, then tokenizes; about 10-20 minutes):

    python -m harness.data
    python -m harness.data --train-txt path/train.txt --valid-txt path/valid.txt   # local files

This writes to data.dir from configs/harness.yaml:

    tokenizer.json   byte-level BPE trained on the first part of the train text
    train.bin        all training tokens, uint16, stories separated by <|endoftext|>
    val.bin          half of the official validation stories (even-numbered ones)
    test.bin         the other half (odd-numbered), only looked at for final results
    meta.json        token and byte counts per split, and hashes of every file

Every result file records meta.json's hashes, so you can check that two runs
really saw the same tokens.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

from harness.config import load_harness

EOT = "<|endoftext|>"
URLS = {
    "tinystories": {
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    },
}


# --------------------------------------------------------------------------
# Preparing the data (run once)
# --------------------------------------------------------------------------

def download(url, dest):
    if dest.exists():
        print(f"have {dest}")
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def iter_stories(path, max_bytes=None):
    """Yield the stories in a TinyStories text file one at a time, without
    reading the whole file into memory."""
    buffer, read = "", 0
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(1 << 22)
            read += len(chunk)
            if not chunk or (max_bytes and read > max_bytes):
                break
            buffer += chunk
            *stories, buffer = buffer.split(EOT)
            for s in stories:
                if s.strip():
                    yield s.strip()
    if buffer.strip() and not max_bytes:
        yield buffer.strip()


def train_tokenizer(train_txt, vocab_size, max_bytes, out_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_stories(train_txt, max_bytes), trainer)
    tok.save(str(out_path))
    print(f"tokenizer: {tok.get_vocab_size()} tokens -> {out_path}")


def tokenize_to_bin(stories, tokenizer, out_path, batch=10000):
    """Write the token ids of all stories to a uint16 file, each story
    followed by the <|endoftext|> token. Returns (n_tokens, n_bytes), where
    n_bytes counts the UTF-8 bytes of the text plus one byte per separator
    (needed for bits-per-byte)."""
    eot_id = tokenizer.token_to_id(EOT)
    n_tokens = n_bytes = 0
    with open(out_path, "wb") as f:
        def flush(texts):
            nonlocal n_tokens, n_bytes
            ids = []
            for enc, text in zip(tokenizer.encode_batch(texts), texts):
                ids.extend(enc.ids)
                ids.append(eot_id)
                n_bytes += len(text.encode("utf-8")) + 1
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            n_tokens += len(arr)
            print(f"\r  {out_path.name}: {n_tokens / 1e6:.1f}M tokens", end="", flush=True)

        pending = []
        for story in stories:
            pending.append(story)
            if len(pending) == batch:
                flush(pending)
                pending = []
        if pending:
            flush(pending)
    print()
    return n_tokens, n_bytes


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()[:16]


def prepare(harness, train_txt=None, valid_txt=None):
    from tokenizers import Tokenizer

    cfg = harness["data"]
    out = Path(cfg["dir"])
    out.mkdir(parents=True, exist_ok=True)
    if train_txt is None or valid_txt is None:
        urls = URLS[cfg["dataset"]]
        train_txt, valid_txt = out / "train.txt", out / "valid.txt"
        download(urls["train"], train_txt)
        download(urls["valid"], valid_txt)
    train_txt, valid_txt = Path(train_txt), Path(valid_txt)

    tok_path = out / "tokenizer.json"
    if not tok_path.exists():
        train_tokenizer(train_txt, int(cfg["vocab_size"]), int(cfg["tokenizer_train_bytes"]), tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))
    assert tokenizer.get_vocab_size() <= 65536, "uint16 token files need vocab_size <= 65536"

    valid = list(iter_stories(valid_txt))
    splits = {
        "train": iter_stories(train_txt),
        "val": valid[0::2],
        "test": valid[1::2],
    }
    meta = {"dataset": cfg["dataset"], "vocab_size": tokenizer.get_vocab_size(),
            "eot_id": tokenizer.token_to_id(EOT), "splits": {}}
    for name, stories in splits.items():
        path = out / f"{name}.bin"
        n_tokens, n_bytes = tokenize_to_bin(stories, tokenizer, path)
        meta["splits"][name] = {"tokens": n_tokens, "bytes": n_bytes, "sha256": sha256(path)}
    meta["tokenizer_sha256"] = sha256(tok_path)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


# --------------------------------------------------------------------------
# Reading the data during training and evaluation
# --------------------------------------------------------------------------

def load_meta(harness):
    path = Path(harness["data"]["dir"]) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m harness.data` first")
    return json.loads(path.read_text())


def load_tokenizer(harness):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(harness["data"]["dir"]) / "tokenizer.json"))


def load_tokens(harness, split):
    return np.memmap(Path(harness["data"]["dir"]) / f"{split}.bin", dtype=np.uint16, mode="r")


class TrainBatches:
    """The training data order, fixed by the seed.

    The token stream is cut into non-overlapping windows of seq_len + 1
    tokens (input plus the next-token targets). Each epoch shuffles the window
    order with a NumPy generator seeded by `seed`, and every optimizer step
    takes the next batch_size windows. So for a given seed every model sees
    exactly the same windows in exactly the same order; a model that can
    afford fewer steps under the FLOPs budget simply stops earlier in the same
    sequence.
    """

    def __init__(self, tokens, seq_len, batch_size, seed):
        self.tokens = tokens
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_windows = (len(tokens) - 1) // seq_len
        if self.n_windows < batch_size:
            raise ValueError("not enough training tokens for one batch")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.n_windows)
        self.pos = 0
        self.epoch = 0

    def next_batch(self):
        """Returns (x, y), both (batch_size, seq_len) int64; y is x shifted by one."""
        if self.pos + self.batch_size > self.n_windows:
            self.order = self.rng.permutation(self.n_windows)
            self.pos = 0
            self.epoch += 1
        idx = self.order[self.pos : self.pos + self.batch_size]
        self.pos += self.batch_size
        T = self.seq_len
        rows = np.stack([self.tokens[i * T : i * T + T + 1] for i in idx]).astype(np.int64)
        rows = torch.from_numpy(rows)
        return rows[:, :-1], rows[:, 1:]


def eval_windows(tokens, seq_len, max_tokens=None):
    """Consecutive non-overlapping windows from the start of a split: the same
    windows for every model. Returns (x, y), each (n_windows, seq_len)."""
    n = (len(tokens) - 1) // seq_len
    if max_tokens:
        n = min(n, max(1, int(max_tokens) // seq_len))
    rows = np.asarray(tokens[: n * seq_len + 1], dtype=np.int64)
    x = torch.from_numpy(rows[:-1].reshape(n, seq_len))
    y = torch.from_numpy(rows[1:].reshape(n, seq_len))
    return x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download and tokenize the dataset.")
    p.add_argument("--harness", default="configs/harness.yaml")
    p.add_argument("--train-txt", help="use this local train file instead of downloading")
    p.add_argument("--valid-txt", help="use this local validation file instead of downloading")
    args = p.parse_args()
    prepare(load_harness(args.harness), args.train_txt, args.valid_txt)

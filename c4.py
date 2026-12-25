import gzip
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import torch


ROOT = Path("data/c4")
REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
SPLITS = {
    "train": ("train", 48, 1024, 2357, 4_298_215_483),
    "val": ("validation", 1, 8, 2358, 27_424_234),
}


def download(path):
    if path.is_file():
        return path
    import requests

    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/allenai/c4/resolve/{REVISION}/en/{path.name}"
    partial = path.with_suffix(".gz.part")
    for attempt in range(6):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    for chunk in response.iter_content(8 * 1024**2):
                        out.write(chunk)
            partial.replace(path)
            return path
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def documents(path, seed):
    rng = random.Random(seed)
    with gzip.open(path, "rb") as stream:
        texts = (json.loads(line)["text"] for line in stream)
        buffer = list(islice(texts, 10_000))
        for text in texts:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = text
        rng.shuffle(buffer)
        yield from buffer


def tokenize(paths, seed, count, output):
    import tiktoken

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", "data/tiktoken")
    tokenizer = tiktoken.get_encoding("gpt2")
    threads = int(os.getenv("C4_TOKENIZER_THREADS", "40"))
    random.Random(seed).shuffle(paths)
    partial = output.with_suffix(".bin.part")
    remaining = count
    with partial.open("wb") as out:
        for i, path in enumerate(paths):
            stream = documents(path, seed + i)
            while texts := list(islice(stream, 1024)):
                ids = tokenizer.encode_ordinary_batch(texts, num_threads=threads)
                tokens = np.concatenate([
                    np.asarray(row + [tokenizer.eot_token], dtype=np.uint16) for row in ids
                ])[:remaining]
                tokens.tofile(out)
                remaining -= len(tokens)
                if not remaining:
                    break
            print(f"{output}: {count - remaining:,}/{count:,} tokens", flush=True)
            if not remaining:
                break
    if remaining:
        raise RuntimeError(f"{output}: missing {remaining:,} tokens")
    partial.replace(output)


def ready(split):
    path = ROOT / f"{split}.bin"
    if not path.exists():
        return False
    expected = SPLITS[split][-1]
    if path.stat().st_size != 2 * expected:
        raise ValueError(f"{path}: expected {expected:,} uint16 tokens")
    return True


def prepare():
    raw = ROOT / "raw" / REVISION / "en"
    for split, (name, shards, total, seed, count) in SPLITS.items():
        output = ROOT / f"{split}.bin"
        if ready(split):
            continue
        raw.mkdir(parents=True, exist_ok=True)
        paths = [raw / f"c4-{name}.{i:05d}-of-{total:05d}.json.gz" for i in range(shards)]
        print(f"Fetching {shards} C4 {name} shards", flush=True)
        with ThreadPoolExecutor(int(os.getenv("C4_DOWNLOAD_WORKERS", "16"))) as pool:
            paths = list(pool.map(download, paths))
        tokenize(paths, seed, count, output)


class Reader:
    def __init__(self, split, seed, *, batch_size=256, length=512, replacement=False):
        if split not in SPLITS or batch_size < 1 or length < 1:
            raise ValueError("Invalid split, batch size or sequence length")
        self.path = ROOT / f"{split}.bin"
        if not ready(split):
            raise FileNotFoundError(f"Missing {self.path}. Run python c4.py first.")
        self.seed = seed
        self.batch_size = batch_size
        self.length = length
        self.replacement = replacement
        self.starts = self.path.stat().st_size // 2 - length - 1
        self.sequences = self.starts // length - 1
        self.batches = self.sequences // batch_size
        self.epoch = None
        if self.starts < 1 or (not replacement and self.batches < 1):
            raise ValueError(f"{self.path} is too short for one batch")

    def batch(self, step):
        if step < 0:
            raise ValueError("Step must be nonnegative")
        if self.replacement:
            rng = np.random.default_rng(self.seed + step)
            indices = rng.integers(self.starts, size=self.batch_size)
        else:
            epoch, index = divmod(step, self.batches)
            if self.epoch != epoch:
                rng = np.random.default_rng(self.seed + epoch)
                self.order = rng.permutation(self.sequences)
                self.offset = rng.integers(self.length)
                self.epoch = epoch
            start = index * self.batch_size
            indices = self.order[start:start + self.batch_size] * self.length + self.offset
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        rows = np.stack([data[i:i + self.length + 1] for i in indices])
        tokens = torch.from_numpy(rows.astype(np.int64))
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


if __name__ == "__main__":
    prepare()

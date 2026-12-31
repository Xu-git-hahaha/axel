#!/usr/bin/env python3
"""Stream the first FineWeb text column into the 32-step Qwen4 benchmark fixture."""
import argparse
import hashlib
import io
from pathlib import Path
import re
import struct
import time

DATA = "9bb295ddab0e05d785b879661af7260fed5140fc"
TOKENIZER = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
IDS_SHA = "317ddba10a98ec0cd46bc0853a87078cbc8dec7c7b6e717e712f1c2693340293"
COUNT = 32 * 1024 + 1
EOS = 248044


class RangeReader(io.RawIOBase):
    """A seekable, bounded HTTP range source for PyArrow's Parquet reader."""

    def __init__(self, session, url):
        self.session, self.url = session, url
        self.pos, self.size = 0, None
        if self.fetch(0, 4) != b"PAR1":
            raise ValueError("Unexpected Parquet signature")

    def fetch(self, offset, size):
        if not 0 < size <= 64 * 1024**2:
            raise ValueError(f"Unexpected range length {size}")
        end = offset + size - 1
        headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            try:
                with self.session.get(self.url, headers=headers, timeout=(15, 60), stream=True) as r:
                    span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if r.status_code != 206 or not span or tuple(map(int, span.groups()[:2])) != (offset, end):
                        raise OSError(f"Byte range request failed with status {r.status_code}")
                    length = int(span[3])
                    if self.size not in (None, length):
                        raise OSError("File size changed between requests")
                    self.size = length
                    data = r.raw.read(size + 1)
                    if len(data) != size:
                        raise OSError("Incorrect byte range length")
                    return data
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("Negative file position")
        self.pos = pos
        return pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        remaining = self.size - self.pos
        n = remaining if n < 0 else min(n, remaining)
        if n <= 0:
            return b""
        data = self.fetch(self.pos, n)
        self.pos += n
        return data


def encode(source, raw, count=COUNT):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer checksum")
    tok = Tokenizer.from_str(raw.decode("utf-8"))
    if tok.id_to_token(EOS) != "<|endoftext|>":
        raise ValueError("Unexpected EOS token")
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True
    ids = []
    pf = pq.ParquetFile(source, pre_buffer=False)
    groups = [0] if count <= COUNT else list(range(pf.num_row_groups))
    for batch in pf.iter_batches(batch_size=16, row_groups=groups, columns=["text"], use_threads=False):
        for doc in tok.encode_batch(batch.column(0).to_pylist(), add_special_tokens=False):
            ids.extend(doc.ids)
            ids.append(EOS)
            if len(ids) >= count:
                return struct.pack(f"<{count}i", *ids[:count])
    raise ValueError("Not enough tokens in the Parquet shard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=32, help="Number of 1024-token steps (default: 32)")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json at the pinned revision")
    parser.add_argument("--parquet", type=Path, help="Local 000_00000.parquet at the pinned revision")
    parser.add_argument("--origin", default="https://huggingface.co", help="Hugging Face endpoint")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if args.output.exists():
        parser.error("Choose a new output file")
    count = args.steps * 1024 + 1
    import requests

    origin = args.origin.rstrip("/")
    tok_url = f"{origin}/Qwen/Qwen4-35B-A3B/resolve/{TOKENIZER}/tokenizer-compat/tokenizer.json"
    data_url = f"{origin}/datasets/HuggingFaceFW/fineweb/resolve/{DATA}/sample/10BT/000_00000.parquet"
    with requests.Session() as session:
        if args.tokenizer:
            raw = args.tokenizer.read_bytes()
        else:
            response = session.get(tok_url, timeout=90)
            response.raise_for_status()
            raw = response.content
        with (args.parquet.open("rb") if args.parquet else RangeReader(session, data_url)) as source:
            result = encode(source, raw, count=count)
    digest = hashlib.sha256(result).hexdigest()
    if count == COUNT and digest != IDS_SHA:
        raise ValueError("Token stream differs from the published fixture")
    with args.output.open("xb") as out:
        out.write(result)
    print(count, "tokens", digest)


if __name__ == "__main__":
    main()

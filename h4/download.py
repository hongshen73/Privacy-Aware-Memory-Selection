"""Fetch only the versioned H4 checkpoint. No dataset or account is needed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from .base import WEIGHT, fingerprint

URL = "https://github.com/hongshen73/Privacy-Aware-Memory-Selection/releases/download/v1.0.0/u6.safetensors"
SIZE = 562029436
PART_SIZE = 32 * 1024 * 1024


def fetch(out, url, expected):
    """Retry transient failures from the beginning of the current asset only."""
    offset = out.tell()
    for attempt in range(4):
        out.seek(offset)
        out.truncate()
        try:
            with urlopen(url, timeout=90) as source:
                if not source.url.startswith("https://"):
                    raise ValueError("Expected an HTTPS release asset")
                remaining = expected
                while remaining > 0:
                    chunk = source.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise OSError("Incomplete asset")
                    out.write(chunk)
                    remaining -= len(chunk)
                if source.read(1):
                    raise ValueError("Unexpected asset size")
            return True
        except HTTPError as error:
            error.close()
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Release download failed (HTTP {error.code})") from None
        except (HTTPException, OSError):
            pass
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError("Release download did not complete after four attempts")


def get_part(i):
    buffer = BytesIO()
    fetch(buffer, f"{URL}.part{i + 1:02d}", min(PART_SIZE, SIZE - i * PART_SIZE))
    return buffer.getvalue()


def download(out):
    parts = (SIZE + PART_SIZE - 1) // PART_SIZE
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, parts, 4):
            indices = range(start, min(start + 4, parts))
            for i, data in zip(indices, pool.map(get_part, indices)):
                out.write(data)
                print(f"Received checkpoint part {i + 1}/{parts}", flush=True)


def install(directory, *, check=False):
    directory = Path(directory)
    dest = directory / "u6.safetensors"
    if dest.exists() or check:
        fingerprint(dest, WEIGHT)
        return dest
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as out:
            temporary = Path(out.name)
            download(out)
        if temporary.stat().st_size != SIZE:
            raise ValueError("Incomplete checkpoint")
        fingerprint(temporary, WEIGHT)
        os.replace(temporary, dest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models"))
    parser.add_argument(
        "--check", action="store_true", help="Verify local checkpoint without downloading"
    )
    args = parser.parse_args()
    print("Verified", install(args.directory, check=args.check), WEIGHT)


if __name__ == "__main__":
    main()

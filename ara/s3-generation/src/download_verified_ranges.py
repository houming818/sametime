#!/usr/bin/env python3
"""Resumable parallel HTTP range download with a required SHA-256 digest."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_length(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        value = response.headers.get("x-goog-stored-content-length")
        if value is None:
            value = response.headers.get("content-length")
        if value is None:
            raise RuntimeError("server did not provide content length")
        if "bytes" not in response.headers.get("accept-ranges", "").lower():
            raise RuntimeError("server does not advertise byte ranges")
        return int(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and sha256(output) == args.sha256:
        print(f"already verified: {output}", flush=True)
        return

    total = content_length(args.url)
    workers = max(1, min(args.workers, total))
    part_dir = output.with_name(output.name + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for index in range(workers):
        start = total * index // workers
        end = total * (index + 1) // workers - 1
        ranges.append((index, start, end))

    progress_lock = threading.Lock()
    completed = 0

    def fetch(item: tuple[int, int, int]) -> tuple[int, int]:
        nonlocal completed
        index, start, end = item
        path = part_dir / f"part-{index:03d}"
        expected = end - start + 1
        have = path.stat().st_size if path.exists() else 0
        if have > expected:
            raise RuntimeError(f"oversized partial range: {path}")
        failures = 0
        while have < expected:
            request = urllib.request.Request(
                args.url,
                headers={"Range": f"bytes={start + have}-{end}"},
            )
            before = have
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"range {index} returned HTTP {response.status}, expected 206"
                        )
                    with path.open("ab") as handle:
                        while True:
                            block = response.read(4 * 1024 * 1024)
                            if not block:
                                break
                            handle.write(block)
                            have += len(block)
            except Exception as exc:
                failures += 1
                have = path.stat().st_size if path.exists() else 0
                if failures > 30:
                    raise RuntimeError(
                        f"range {index} exceeded retry budget at {have}/{expected} bytes"
                    ) from exc
                print(
                    f"range {index} reconnect {failures}: {have}/{expected} bytes "
                    f"after {type(exc).__name__}",
                    flush=True,
                )
                time.sleep(min(10, failures))
                continue
            have = path.stat().st_size
            if have == before:
                failures += 1
                if failures > 30:
                    raise RuntimeError(f"range {index} made no progress")
                time.sleep(min(10, failures))
        actual = path.stat().st_size
        if actual != expected:
            raise RuntimeError(f"range {index} has {actual} bytes, expected {expected}")
        with progress_lock:
            completed += 1
            print(f"range {completed}/{workers} complete: {index}", flush=True)
        return index, actual

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch, item) for item in ranges]
        for future in as_completed(futures):
            future.result()

    assembling = output.with_name(output.name + ".assembling")
    with assembling.open("wb") as destination:
        for index, _, _ in ranges:
            with (part_dir / f"part-{index:03d}").open("rb") as source:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
    if assembling.stat().st_size != total:
        raise RuntimeError(f"assembled size {assembling.stat().st_size}, expected {total}")
    digest = sha256(assembling)
    if digest != args.sha256:
        raise RuntimeError(f"SHA-256 mismatch: {digest}")
    os.replace(assembling, output)
    print(f"verified {digest}  {output}", flush=True)


if __name__ == "__main__":
    main()

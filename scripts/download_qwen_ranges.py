"""Resumable public-Hub HTTP ranges, verified against each pinned LFS SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download


def download_shard(repo, revision, name, workers, chunk_bytes):
    url = hf_hub_url(repo, name, revision=revision)
    meta = get_hf_file_metadata(url)
    digest, size = meta.etag, meta.size
    if not size or len(digest) != 64:
        raise ValueError("Expected a pinned LFS object with SHA-256 and known size")
    cache = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--"))
    blob = cache / "blobs" / digest
    snapshot = cache / "snapshots" / revision / name
    parts = cache / "range_parts" / digest
    download_verified_file(url, digest, size, name, blob, snapshot, parts, workers, chunk_bytes)


def download_verified_file(url, digest, size, name, blob, snapshot, parts, workers, chunk_bytes):
    blob.parent.mkdir(parents=True, exist_ok=True)
    if blob.exists() and blob.stat().st_size == size:
        print(f"Already cached: {name}", flush=True)
        return
    parts.mkdir(parents=True, exist_ok=True)
    # Preserve all complete contiguous ranges from the official downloader.
    incomplete = blob.with_name(blob.name + ".incomplete")
    if incomplete.exists():
        with incomplete.open("rb") as source:
            for index in range(incomplete.stat().st_size // chunk_bytes):
                part = parts / f"{index:05d}"
                data = source.read(chunk_bytes)
                if not part.exists():
                    part.write_bytes(data)

    def fetch(index):
        start = index * chunk_bytes
        end = min(size, start + chunk_bytes) - 1
        expected = end - start + 1
        part = parts / f"{index:05d}"
        if part.exists() and part.stat().st_size == expected:
            return expected
        last_error = None
        for attempt in range(6):
            temp = part.with_suffix(".partial")
            try:
                offset = temp.stat().st_size if temp.exists() else 0
                if offset > expected:
                    raise ValueError("Oversized partial file; inspect preserved download")
                if offset == expected:
                    temp.replace(part)
                    return expected
                resume_at = start + offset
                request = urllib.request.Request(url, headers={"Range": f"bytes={resume_at}-{end}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {resume_at}-{end}/{size}":
                        raise ValueError("Server returned the wrong byte range")
                    with temp.open("ab") as handle:
                        count = offset
                        while data := response.read(1024 * 1024):
                            count += len(data)
                            if count > expected:
                                raise ValueError("Oversized range response")
                            handle.write(data)
                if temp.stat().st_size != expected:
                    raise ValueError("Incomplete byte range")
                temp.replace(part)
                return expected
            except Exception as error:
                last_error = error
                time.sleep(min(10, 1 + attempt * 2))
        raise RuntimeError(f"Range {index} failed: {last_error}")

    completed = 0
    count = (size + chunk_bytes - 1) // chunk_bytes
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch, i) for i in range(count)]
        for future in as_completed(futures):
            completed += future.result()
            print(f"{name}: {completed/size:.1%} ({completed/1e9:.2f}/{size/1e9:.2f} GB)", flush=True)
    temporary = blob.with_name(blob.name + ".assembling")
    sha = hashlib.sha256()
    with temporary.open("wb") as output:
        for i in range(count):
            with (parts / f"{i:05d}").open("rb") as source:
                while data := source.read(8 * 1024 * 1024):
                    sha.update(data)
                    output.write(data)
    if temporary.stat().st_size != size or sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}; all partial artifacts retained")
    temporary.replace(blob)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
    print(f"Verified SHA-256: {name} {digest}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mib", type=int, default=64)
    args = ap.parse_args()
    model = json.loads(args.config.read_text())["model"]
    repo, revision = model["model_id"], model["revision"]
    snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.jinja"]))
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for name in sorted(set(index["weight_map"].values())):
        download_shard(repo, revision, name, args.workers, args.chunk_mib * 1024**2)
    print(f"Pinned model ready: {snapshot}", flush=True)


if __name__ == "__main__":
    main()

"""Download HANCOCK WSI_UNI_encodings.zip (9.65 GB) with resumable parallel HTTP Range streams.

Saves to data/raw/WSI_UNI_encodings.zip and verifies ZIP Central Directory integrity upon completion.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import concurrent.futures
import http.client
import json
import os
import ssl
import struct
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path


EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path, load_project_paths

URL = "https://hancock.research.fau.eu/public/assets/WSI_UNI_encodings.zip"
EXPECTED_SIZE = 9_648_590_675
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB -> 2301 chunks
NUM_WORKERS = 36


def main(target_raw_dir: Path | None = None) -> None:
    paths = load_project_paths()
    raw_dir = target_raw_dir if target_raw_dir is not None else (paths.data_root / "raw")
    dest = assert_writable_path(raw_dir / "WSI_UNI_encodings.zip")
    state_path = assert_writable_path(raw_dir / "WSI_UNI_encodings.bitmap.json")
    dest.parent.mkdir(parents=True, exist_ok=True)

    n_chunks = (EXPECTED_SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE

    done_chunks: set[int] = set()
    if state_path.is_file() and dest.is_file():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if saved.get("expected_size") == EXPECTED_SIZE and saved.get("chunk_size") == CHUNK_SIZE:
                done_chunks = set(int(x) for x in saved.get("done_chunks", []))
        except Exception:
            done_chunks = set()
    elif dest.is_file():
        existing_len = dest.stat().st_size
        if 0 < existing_len < EXPECTED_SIZE:
            with dest.open("rb") as f:
                magic = f.read(4)
            if magic == b"PK\x03\x04":
                valid_full_chunks = existing_len // CHUNK_SIZE
                done_chunks = set(range(valid_full_chunks))
                print(f"Recovered {valid_full_chunks} full 4-MiB chunks from partial curl download.")

    # Open or create sparse/sized target file without truncating existing valid bytes
    mode = "r+b" if dest.is_file() else "w+b"
    fp = dest.open(mode)
    fp.seek(EXPECTED_SIZE - 1)
    last_byte = fp.read(1)
    if len(last_byte) == 0:
        fp.seek(EXPECTED_SIZE - 1)
        fp.write(b"\x00")
        fp.flush()

    write_lock = threading.Lock()
    state_lock = threading.Lock()
    bytes_downloaded_session = 0
    t_start = time.time()
    last_log_time = t_start

    def save_state() -> None:
        tmp = state_path.with_suffix(".tmp")
        payload = {
            "expected_size": EXPECTED_SIZE,
            "chunk_size": CHUNK_SIZE,
            "done_count": len(done_chunks),
            "total_chunks": n_chunks,
            "done_chunks": sorted(done_chunks),
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(state_path)

    with state_lock:
        save_state()

    todo = [c for c in range(n_chunks) if c not in done_chunks]
    print(
        f"Target: {dest} ({EXPECTED_SIZE:,} bytes, {n_chunks} chunks of 4 MiB). "
        f"Already done: {len(done_chunks)}, remaining: {len(todo)}."
    )
    if not todo:
        fp.close()
        with zipfile.ZipFile(dest, "r") as zf:
            print(f"Verified ZIP archive with {len(zf.infolist())} entries.")
        return

    parsed = urllib.parse.urlparse(URL)
    host = parsed.netloc
    req_path = parsed.path
    ssl_ctx = ssl.create_default_context()

    q_lock = threading.Lock()
    todo_idx = 0

    def next_chunk() -> int | None:
        nonlocal todo_idx
        with q_lock:
            if todo_idx >= len(todo):
                return None
            c = todo[todo_idx]
            todo_idx += 1
            return c

    def worker(wid: int) -> None:
        nonlocal bytes_downloaded_session, last_log_time
        time.sleep(wid * 0.08)  # Stagger initial TLS handshakes
        conn: http.client.HTTPSConnection | None = None

        while True:
            cid = next_chunk()
            if cid is None:
                break
            start = cid * CHUNK_SIZE
            end = min(EXPECTED_SIZE - 1, start + CHUNK_SIZE - 1)
            expected_len = end - start + 1

            attempt = 0
            while True:
                attempt += 1
                try:
                    if conn is None:
                        conn = http.client.HTTPSConnection(host, timeout=45, context=ssl_ctx)
                    conn.request(
                        "GET",
                        req_path,
                        headers={
                            "Range": f"bytes={start}-{end}",
                            "Connection": "keep-alive",
                            "User-Agent": "survicmil_eval/1.0",
                        },
                    )
                    resp = conn.getresponse()
                    if resp.status not in (200, 206):
                        _ = resp.read()
                        raise RuntimeError(f"HTTP {resp.status}")
                    buf = bytearray()
                    while len(buf) < expected_len:
                        block = resp.read(min(262144, expected_len - len(buf)))
                        if not block:
                            break
                        buf.extend(block)
                    if len(buf) != expected_len:
                        raise RuntimeError(f"Short read {len(buf)}/{expected_len}")

                    with write_lock:
                        fp.seek(start)
                        fp.write(buf)

                    with state_lock:
                        done_chunks.add(cid)
                        bytes_downloaded_session += expected_len
                        now = time.time()
                        if len(done_chunks) % 20 == 0 or len(done_chunks) == n_chunks:
                            fp.flush()
                            save_state()
                        if now - last_log_time >= 30.0 or len(done_chunks) == n_chunks:
                            elapsed = max(1e-3, now - t_start)
                            rate_mib = (bytes_downloaded_session / 1048576.0) / elapsed
                            rem_bytes = (n_chunks - len(done_chunks)) * CHUNK_SIZE
                            eta_min = (rem_bytes / 1048576.0) / max(1e-4, rate_mib) / 60.0
                            pct = 100.0 * len(done_chunks) / n_chunks
                            print(
                                f"[{pct:5.1f}%] {len(done_chunks)}/{n_chunks} chunks "
                                f"| speed={rate_mib:.2f} MiB/s | ETA={eta_min:.1f} min",
                                flush=True,
                            )
                            last_log_time = now
                    break
                except Exception:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        conn = None
                    time.sleep(min(10.0, 0.4 * attempt))

        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futs = [pool.submit(worker, w) for w in range(NUM_WORKERS)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    fp.flush()
    fp.close()
    save_state()

    with zipfile.ZipFile(dest, "r") as zf:
        infos = zf.infolist()
        print(f"Download complete and ZIP verified: {len(infos)} entries, {dest.stat().st_size:,} bytes.", flush=True)


if __name__ == "__main__":
    main()

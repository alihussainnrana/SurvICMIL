"""Download and SHA-256-verify the frozen step-4000 survival checkpoint.

Usage:
    python checkpoints/download_checkpoint.py
    python checkpoints/download_checkpoint.py --url <DIRECT_ASSET_URL>
    python checkpoints/download_checkpoint.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

CKPT_DIR = Path(__file__).resolve().parent
SHA256SUMS_PATH = CKPT_DIR / "SHA256SUMS.txt"
DEFAULT_FILENAME = "checkpoint_step_0004000.pt"
FALLBACK_SHA256 = "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90"

# Populate [GITHUB_REPO_URL] and [ZENODO_RECORD_ID] alongside CITATION.cff upon public release.
DEFAULT_RELEASE_URLS: tuple[str, ...] = (
    "[GITHUB_REPO_URL]/releases/download/v1.0.0/checkpoint_step_0004000.pt",
    "https://zenodo.org/records/[ZENODO_RECORD_ID]/files/checkpoint_step_0004000.pt?download=1",
)


def read_expected_sha256(sums_path: Path = SHA256SUMS_PATH, target_name: str = DEFAULT_FILENAME) -> str:
    """Read the expected SHA-256 digest for ``target_name`` from ``SHA256SUMS.txt``."""
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing checksum manifest: {sums_path}")
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1].lstrip("*") == target_name:
            return parts[0].lower()
    return FALLBACK_SHA256


def compute_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_checkpoint_sha256(ckpt_path: Path, expected_sha256: str) -> str:
    """Verify ``ckpt_path`` matches ``expected_sha256``; raise ValueError on mismatch."""
    actual = compute_sha256(ckpt_path)
    if actual != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {ckpt_path}:\n"
            f"  expected: {expected_sha256.lower()}\n"
            f"  actual:   {actual}"
        )
    return actual


def _download_to_temp(url: str, tmp_path: Path, timeout_s: int = 120) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "survicmil-checkpoint-downloader/1.0"})
    total = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out_fh:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out_fh.write(buf)
            total += len(buf)
    return total


def download_checkpoint(
    *,
    out_path: Path = CKPT_DIR / DEFAULT_FILENAME,
    sums_path: Path = SHA256SUMS_PATH,
    url: str | None = None,
    local_file: Path | None = None,
    force: bool = False,
    verify_only: bool = False,
) -> Path:
    """Ensure ``out_path`` exists and matches the SHA-256 recorded in ``sums_path``."""
    expected_sha = read_expected_sha256(sums_path, out_path.name)

    if verify_only:
        if not out_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for verification: {out_path}")
        actual = verify_checkpoint_sha256(out_path, expected_sha)
        print(f"OK: {out_path} verified (SHA-256 = {actual})")
        return out_path

    if out_path.is_file() and not force:
        actual = verify_checkpoint_sha256(out_path, expected_sha)
        print(f"Checkpoint already present and verified: {out_path} (SHA-256 = {actual})")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    if local_file is not None:
        src = Path(local_file)
        if not src.is_file():
            raise FileNotFoundError(f"Local source checkpoint not found: {src}")
        shutil.copy2(src, tmp_path)
        try:
            actual = verify_checkpoint_sha256(tmp_path, expected_sha)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        tmp_path.replace(out_path)
        print(f"Copied and verified {out_path} ({out_path.stat().st_size:,} bytes, SHA-256 = {actual})")
        return out_path

    env_url = os.environ.get("SURVICMIL_CHECKPOINT_URL", "").strip()
    candidates: list[str] = []
    if url:
        candidates.append(url.strip())
    elif env_url:
        candidates.append(env_url)
    else:
        candidates.extend(u for u in DEFAULT_RELEASE_URLS if "[" not in u and "]" not in u)

    if not candidates:
        raise RuntimeError(
            "Release URL placeholders in checkpoints/download_checkpoint.py have not been populated yet. "
            "Pass --url <GITHUB_RELEASE_OR_ZENODO_URL>, set SURVICMIL_CHECKPOINT_URL, or pass --local-file <PATH>."
        )

    errors: list[str] = []
    for cand_url in candidates:
        print(f"Downloading {out_path.name} from {cand_url} ...")
        try:
            n_bytes = _download_to_temp(cand_url, tmp_path)
            actual = verify_checkpoint_sha256(tmp_path, expected_sha)
            tmp_path.replace(out_path)
            print(f"Downloaded and verified {out_path} ({n_bytes:,} bytes, SHA-256 = {actual})")
            return out_path
        except (urllib.error.URLError, OSError, ValueError) as exc:
            tmp_path.unlink(missing_ok=True)
            errors.append(f"{cand_url}: {exc}")

    raise RuntimeError("Failed to download and verify checkpoint from all sources:\n  " + "\n  ".join(errors))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--out",
        type=Path,
        default=CKPT_DIR / DEFAULT_FILENAME,
        help=f"Destination path (default: checkpoints/{DEFAULT_FILENAME})",
    )
    p.add_argument(
        "--url",
        default=None,
        help="Direct GitHub Release or Zenodo asset URL (overrides defaults / SURVICMIL_CHECKPOINT_URL)",
    )
    p.add_argument(
        "--local-file",
        type=Path,
        default=None,
        help="Copy from a local checkpoint_step_0004000.pt file and verify SHA-256",
    )
    p.add_argument("--force", action="store_true", help="Re-download even if destination exists and passes SHA-256")
    p.add_argument("--verify-only", action="store_true", help="Verify existing checkpoint against SHA256SUMS.txt")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    download_checkpoint(
        out_path=args.out,
        url=args.url,
        local_file=args.local_file,
        force=args.force,
        verify_only=args.verify_only,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

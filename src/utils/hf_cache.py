"""Reading the Hugging Face hub cache."""

from __future__ import annotations

from pathlib import Path


def hub_repo_complete(repo: Path) -> bool:
    """Whether a hub cache folder (``models--org--name``) holds a finished download: a snapshot with files in it
    and no blob still being written. A download that stopped half-way leaves ``blobs/*.incomplete`` and maybe no
    snapshot at all."""
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        return False
    blobs = repo / "blobs"
    if blobs.is_dir() and any(blobs.glob("*.incomplete")):
        return False
    return any(path.is_file() for snapshot in snapshots.iterdir() if snapshot.is_dir() for path in snapshot.rglob("*"))

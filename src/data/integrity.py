"""Data validation / integrity checks: checksum verification (System Specification Section 11 requirements;
concrete motivation is Section 6's account of REG 2025's server being taken offline after a
malware detection and its data needing to be "fully cleared and reuploaded" -- downloaded files
must be verified against a known-good checksum before use, not trusted on arrival, and that
applies equally to the primary TCGA-Reports/GDC sources this project actually uses).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

_CHUNK_SIZE = 1 << 20  # stream in 1 MiB chunks -- WSIs can be multiple GB, never load whole-file


def compute_checksum(path: str | Path, algorithm: str = "md5") -> str:
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checksum(path: str | Path, expected: str, algorithm: str = "md5") -> bool:
    return compute_checksum(path, algorithm).lower() == expected.strip().lower()


@dataclass(frozen=True)
class IntegrityCheckResult:
    path: str
    exists: bool
    nonempty: bool
    expected_checksum: Optional[str]
    actual_checksum: Optional[str]
    checksum_ok: Optional[bool]  # None when no expected checksum was supplied
    ok: bool


def check_file_integrity(
    path: str | Path, expected_checksum: Optional[str] = None, algorithm: str = "md5"
) -> IntegrityCheckResult:
    p = Path(path)
    exists = p.is_file()
    nonempty = exists and p.stat().st_size > 0

    actual_checksum: Optional[str] = None
    checksum_ok: Optional[bool] = None
    if exists and nonempty:
        actual_checksum = compute_checksum(p, algorithm)
        if expected_checksum is not None:
            checksum_ok = actual_checksum.lower() == expected_checksum.strip().lower()

    ok = exists and nonempty and (checksum_ok is not False)

    return IntegrityCheckResult(
        path=str(path),
        exists=exists,
        nonempty=nonempty,
        expected_checksum=expected_checksum,
        actual_checksum=actual_checksum,
        checksum_ok=checksum_ok,
        ok=ok,
    )


def verify_manifest(
    records: Iterable[Mapping[str, str]],
    path_key: str = "path",
    checksum_key: str = "checksum",
    algorithm: str = "md5",
) -> list[IntegrityCheckResult]:
    """Run check_file_integrity over every record in a manifest (e.g. a parsed GDC manifest)."""
    results = []
    for record in records:
        results.append(
            check_file_integrity(
                record[path_key], expected_checksum=record.get(checksum_key), algorithm=algorithm
            )
        )
    return results

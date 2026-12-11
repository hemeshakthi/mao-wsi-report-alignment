"""Patient-level train/val/test splitting (System Specification Section 11, item 2).

MUST be patient-level, not slide-level: some patients have multiple specimens, and slide-level
splitting risks the same patient appearing in more than one split -- most importantly, in both
training data and the correspondence-recovery evaluation set in data/eval/expert_annotations/,
which would silently invalidate H1/H2 (System Specification Section 11 item 2, Section 8).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Generic, List, Sequence, TypeVar

T = TypeVar("T")

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SplitResult(Generic[T]):
    train: List[T]
    val: List[T]
    test: List[T]


def patient_level_split(
    records: Sequence[T],
    patient_id_fn: Callable[[T], str],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> SplitResult[T]:
    """Split `records` into train/val/test by shuffling *patient IDs* (not records) and
    assigning every record for a given patient to that patient's split, so no patient can ever
    straddle a split boundary."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError(
            f"train_frac + val_frac + test_frac must sum to 1.0, got "
            f"{train_frac} + {val_frac} + {test_frac} = {train_frac + val_frac + test_frac}"
        )
    for name, frac in (("train_frac", train_frac), ("val_frac", val_frac), ("test_frac", test_frac)):
        if frac < 0:
            raise ValueError(f"{name} must be non-negative, got {frac}")

    patient_ids = sorted({patient_id_fn(r) for r in records})
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    # remainder goes to test, so rounding never drops or duplicates a patient
    n_val = min(n_val, n - n_train)

    train_ids = set(patient_ids[:n_train])
    val_ids = set(patient_ids[n_train : n_train + n_val])
    test_ids = set(patient_ids[n_train + n_val :])

    train = [r for r in records if patient_id_fn(r) in train_ids]
    val = [r for r in records if patient_id_fn(r) in val_ids]
    test = [r for r in records if patient_id_fn(r) in test_ids]

    return SplitResult(train=train, val=val, test=test)


def assert_no_patient_leakage(
    *groups: Sequence[T], patient_id_fn: Callable[[T], str], group_names: Sequence[str] | None = None
) -> None:
    """Raise ValueError if any patient_id appears in more than one of the given groups.

    Always include the expert-annotation correspondence-recovery eval set (System Specification Section 8)
    as one of the groups here, not just train/val/test against each other -- that's the leakage
    case Section 11 item 2 explicitly warns about.
    """
    names = list(group_names) if group_names is not None else [f"group_{i}" for i in range(len(groups))]
    if len(names) != len(groups):
        raise ValueError("group_names must have the same length as the number of groups")

    owner: dict[str, str] = {}
    for name, group in zip(names, groups):
        for record in group:
            pid = patient_id_fn(record)
            if pid in owner and owner[pid] != name:
                raise ValueError(
                    f"patient {pid!r} appears in both {owner[pid]!r} and {name!r} -- "
                    "patient-level split integrity violated (System Specification Section 11, item 2)"
                )
            owner[pid] = name

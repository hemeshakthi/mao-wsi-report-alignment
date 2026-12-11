from dataclasses import dataclass

import pytest

from src.data.splitting import assert_no_patient_leakage, patient_level_split


@dataclass(frozen=True)
class Record:
    patient_id: str
    slide_id: str


def _patient_id(record: Record) -> str:
    return record.patient_id


def _make_records(n_patients: int, slides_per_patient: int = 2):
    records = []
    for p in range(n_patients):
        for s in range(slides_per_patient):
            records.append(Record(patient_id=f"TCGA-XX-{p:04d}", slide_id=f"slide-{p}-{s}"))
    return records


class TestPatientLevelSplit:
    def test_no_patient_appears_in_more_than_one_split(self):
        records = _make_records(n_patients=20, slides_per_patient=3)
        result = patient_level_split(records, _patient_id, seed=0)

        train_patients = {_patient_id(r) for r in result.train}
        val_patients = {_patient_id(r) for r in result.val}
        test_patients = {_patient_id(r) for r in result.test}

        assert train_patients.isdisjoint(val_patients)
        assert train_patients.isdisjoint(test_patients)
        assert val_patients.isdisjoint(test_patients)

    def test_all_slides_of_a_patient_land_in_the_same_split(self):
        records = _make_records(n_patients=15, slides_per_patient=4)
        result = patient_level_split(records, _patient_id, seed=1)

        split_of_patient = {}
        for split_name, group in (("train", result.train), ("val", result.val), ("test", result.test)):
            for r in group:
                pid = _patient_id(r)
                if pid in split_of_patient:
                    assert split_of_patient[pid] == split_name, "a patient's slides were split across groups"
                split_of_patient[pid] = split_name

    def test_all_records_are_assigned_exactly_once(self):
        records = _make_records(n_patients=10, slides_per_patient=2)
        result = patient_level_split(records, _patient_id, seed=2)
        assert len(result.train) + len(result.val) + len(result.test) == len(records)

    def test_split_is_deterministic_given_a_seed(self):
        records = _make_records(n_patients=12, slides_per_patient=2)
        result_a = patient_level_split(records, _patient_id, seed=7)
        result_b = patient_level_split(records, _patient_id, seed=7)
        assert [r.slide_id for r in result_a.train] == [r.slide_id for r in result_b.train]

    def test_fractions_must_sum_to_one(self):
        records = _make_records(n_patients=5)
        with pytest.raises(ValueError, match="sum to 1"):
            patient_level_split(records, _patient_id, train_frac=0.5, val_frac=0.5, test_frac=0.5)

    def test_approximately_respects_requested_fractions(self):
        records = _make_records(n_patients=100, slides_per_patient=1)
        result = patient_level_split(
            records, _patient_id, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=3
        )
        assert 65 <= len(result.train) <= 75
        assert 10 <= len(result.val) <= 20
        assert 10 <= len(result.test) <= 20


class TestAssertNoPatientLeakage:
    def test_passes_on_disjoint_groups(self):
        train = _make_records(5, 1)
        val = [Record(patient_id="TCGA-XX-0999", slide_id="s")]
        assert_no_patient_leakage(train, val, patient_id_fn=_patient_id)

    def test_raises_when_same_patient_in_two_groups(self):
        train = _make_records(3, 1)
        leaking = [Record(patient_id=train[0].patient_id, slide_id="leaked-slide")]
        with pytest.raises(ValueError, match="appears in both"):
            assert_no_patient_leakage(train, leaking, patient_id_fn=_patient_id)

    def test_catches_leakage_specifically_into_the_eval_annotation_set(self):
        # the concrete scenario System Specification Section 11 item 2 warns about: a patient present in
        # both training data and the expert-annotation correspondence-recovery eval set.
        train_records = _make_records(4, 2)
        eval_records = [Record(patient_id=train_records[0].patient_id, slide_id="eval-slide")]
        with pytest.raises(ValueError):
            assert_no_patient_leakage(
                train_records, [], [], eval_records,
                patient_id_fn=_patient_id,
                group_names=["train", "val", "test", "eval_annotations"],
            )

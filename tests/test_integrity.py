import hashlib

import pytest

from src.data.integrity import check_file_integrity, compute_checksum, verify_checksum, verify_manifest


@pytest.fixture
def sample_file(tmp_path):
    path = tmp_path / "sample.txt"
    content = b"synthetic pathology report fixture, not real patient data"
    path.write_bytes(content)
    return path, content


class TestComputeChecksum:
    def test_matches_hashlib_reference(self, sample_file):
        path, content = sample_file
        assert compute_checksum(path, "md5") == hashlib.md5(content).hexdigest()

    def test_supports_sha256(self, sample_file):
        path, content = sample_file
        assert compute_checksum(path, "sha256") == hashlib.sha256(content).hexdigest()


class TestVerifyChecksum:
    def test_correct_checksum_passes(self, sample_file):
        path, content = sample_file
        assert verify_checksum(path, hashlib.md5(content).hexdigest()) is True

    def test_case_insensitive_comparison(self, sample_file):
        path, content = sample_file
        assert verify_checksum(path, hashlib.md5(content).hexdigest().upper()) is True

    def test_wrong_checksum_fails(self, sample_file):
        path, _ = sample_file
        assert verify_checksum(path, "0" * 32) is False


class TestCheckFileIntegrity:
    def test_missing_file_fails(self, tmp_path):
        result = check_file_integrity(tmp_path / "does_not_exist.svs")
        assert result.exists is False
        assert result.ok is False

    def test_empty_file_fails(self, tmp_path):
        path = tmp_path / "empty.svs"
        path.write_bytes(b"")
        result = check_file_integrity(path)
        assert result.exists is True
        assert result.nonempty is False
        assert result.ok is False

    def test_correct_checksum_passes(self, sample_file):
        path, content = sample_file
        result = check_file_integrity(path, expected_checksum=hashlib.md5(content).hexdigest())
        assert result.checksum_ok is True
        assert result.ok is True

    def test_wrong_checksum_fails_even_though_file_exists(self, sample_file):
        # This is the REG 2025 malware/reupload scenario (System Specification Section 6): a file can exist
        # and be non-empty yet still not be the file it claims to be.
        path, _ = sample_file
        result = check_file_integrity(path, expected_checksum="0" * 32)
        assert result.exists is True
        assert result.nonempty is True
        assert result.checksum_ok is False
        assert result.ok is False

    def test_no_expected_checksum_only_checks_existence(self, sample_file):
        path, _ = sample_file
        result = check_file_integrity(path)
        assert result.checksum_ok is None
        assert result.ok is True


class TestVerifyManifest:
    def test_runs_over_all_records(self, tmp_path):
        good_path = tmp_path / "good.txt"
        good_path.write_bytes(b"good content")
        bad_path = tmp_path / "missing.txt"

        records = [
            {"path": str(good_path), "checksum": hashlib.md5(b"good content").hexdigest()},
            {"path": str(bad_path), "checksum": "deadbeef"},
        ]
        results = verify_manifest(records)
        assert results[0].ok is True
        assert results[1].ok is False

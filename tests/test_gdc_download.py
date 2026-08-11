import subprocess

import pytest

from src.representation.gdc_download import delete_wsi, download_wsi


class TestDownloadWsi:
    def test_missing_gdc_client_raises_clear_error(self, tmp_path):
        # gdc-client is confirmed NOT installed in this dev environment (Phase 3's own report
        # notes this), so this exercises the real "tool missing" path, not a simulated one.
        with pytest.raises(FileNotFoundError, match="not found on PATH"):
            download_wsi("fake-uuid", tmp_path, gdc_client_path="definitely-not-a-real-binary")

    def test_download_failure_raises_with_stderr(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "src.representation.gdc_download.shutil.which", lambda name: "/usr/bin/gdc-client"
        )

        def fake_run(cmd, capture_output, text):
            class Result:
                returncode = 1
                stderr = "simulated network failure"
            return Result()

        monkeypatch.setattr("src.representation.gdc_download.subprocess.run", fake_run)

        with pytest.raises(RuntimeError, match="simulated network failure"):
            download_wsi("fake-uuid", tmp_path, gdc_client_path="gdc-client")

    def test_success_but_no_svs_file_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "src.representation.gdc_download.shutil.which", lambda name: "/usr/bin/gdc-client"
        )

        def fake_run(cmd, capture_output, text):
            # simulate gdc-client succeeding but not actually producing a file (e.g. permissions)
            (tmp_path / "fake-uuid").mkdir(parents=True, exist_ok=True)
            class Result:
                returncode = 0
                stderr = ""
            return Result()

        monkeypatch.setattr("src.representation.gdc_download.subprocess.run", fake_run)

        with pytest.raises(FileNotFoundError, match="no .svs file"):
            download_wsi("fake-uuid", tmp_path, gdc_client_path="gdc-client")

    def test_success_returns_svs_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "src.representation.gdc_download.shutil.which", lambda name: "/usr/bin/gdc-client"
        )

        def fake_run(cmd, capture_output, text):
            slide_dir = tmp_path / "fake-uuid"
            slide_dir.mkdir(parents=True, exist_ok=True)
            (slide_dir / "TCGA-XX-0001-01Z-00-DX1.svs").write_bytes(b"fake slide bytes")
            class Result:
                returncode = 0
                stderr = ""
            return Result()

        monkeypatch.setattr("src.representation.gdc_download.subprocess.run", fake_run)

        result = download_wsi("fake-uuid", tmp_path, gdc_client_path="gdc-client")
        assert result.name == "TCGA-XX-0001-01Z-00-DX1.svs"
        assert result.exists()


class TestDeleteWsi:
    def test_deletes_file_and_empty_parent_dir(self, tmp_path):
        slide_dir = tmp_path / "fake-uuid"
        slide_dir.mkdir()
        svs_path = slide_dir / "slide.svs"
        svs_path.write_bytes(b"fake slide bytes")

        delete_wsi(svs_path)

        assert not svs_path.exists()
        assert not slide_dir.exists()

    def test_leaves_nonempty_parent_dir(self, tmp_path):
        slide_dir = tmp_path / "fake-uuid"
        slide_dir.mkdir()
        svs_path = slide_dir / "slide.svs"
        svs_path.write_bytes(b"fake slide bytes")
        (slide_dir / "other_file.txt").write_text("leave me alone")

        delete_wsi(svs_path)

        assert not svs_path.exists()
        assert slide_dir.exists()  # not removed, since it's not empty

    def test_missing_file_does_not_raise(self, tmp_path):
        delete_wsi(tmp_path / "already_gone" / "slide.svs")

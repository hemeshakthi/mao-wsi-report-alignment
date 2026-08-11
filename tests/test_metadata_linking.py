import pytest

from src.data.metadata_linking import link_wsi_to_reports, parse_tcga_barcode, patient_id_from_barcode


class TestParseTcgaBarcode:
    def test_full_slide_barcode(self):
        b = parse_tcga_barcode("TCGA-3C-AALI-01Z-00-DX1")
        assert b.project == "TCGA"
        assert b.tss == "3C"
        assert b.participant == "AALI"
        assert b.extra_components == ("01Z", "00", "DX1")
        assert b.patient_id == "TCGA-3C-AALI"

    def test_patient_only_barcode(self):
        b = parse_tcga_barcode("TCGA-3C-AALI")
        assert b.patient_id == "TCGA-3C-AALI"
        assert b.extra_components == ()

    def test_patient_id_from_barcode_normalizes_any_granularity(self):
        assert patient_id_from_barcode("TCGA-3C-AALI") == "TCGA-3C-AALI"
        assert patient_id_from_barcode("TCGA-3C-AALI-01Z-00-DX1") == "TCGA-3C-AALI"

    def test_invalid_barcode_raises(self):
        with pytest.raises(ValueError, match="not a valid TCGA barcode"):
            parse_tcga_barcode("not-a-barcode")

    def test_lowercase_project_prefix_rejected(self):
        # TCGA barcodes are conventionally uppercase; being strict here surfaces malformed
        # manifest entries instead of silently accepting them.
        with pytest.raises(ValueError):
            parse_tcga_barcode("tcga-3c-aali")


class TestLinkWsiToReports:
    def test_matches_by_shared_patient_id(self):
        wsi_barcodes = ["TCGA-3C-AALI-01Z-00-DX1", "TCGA-AR-A1AR-01Z-00-DX2"]
        report_ids = ["TCGA-3C-AALI", "TCGA-AR-A1AR"]

        result = link_wsi_to_reports(wsi_barcodes, report_ids)

        assert len(result.matched) == 2
        matched_patients = {m[2] for m in result.matched}
        assert matched_patients == {"TCGA-3C-AALI", "TCGA-AR-A1AR"}
        assert result.unmatched_wsi == []
        assert result.unmatched_reports == []

    def test_unmatched_wsi_and_reports_are_reported(self):
        result = link_wsi_to_reports(
            wsi_barcodes=["TCGA-3C-AALI-01Z-00-DX1", "TCGA-ZZ-ZZZZ-01Z-00-DX1"],
            report_ids=["TCGA-3C-AALI", "TCGA-YY-YYYY"],
        )
        assert len(result.matched) == 1
        assert result.unmatched_wsi == ["TCGA-ZZ-ZZZZ-01Z-00-DX1"]
        assert result.unmatched_reports == ["TCGA-YY-YYYY"]

    def test_invalid_identifiers_are_segregated_not_fatal(self):
        result = link_wsi_to_reports(
            wsi_barcodes=["TCGA-3C-AALI-01Z-00-DX1", "garbage"],
            report_ids=["TCGA-3C-AALI", "also-garbage"],
        )
        assert len(result.matched) == 1
        assert result.invalid_wsi_barcodes == ["garbage"]
        assert result.invalid_report_ids == ["also-garbage"]

    def test_multiple_slides_same_patient_all_match_and_share_patient_id(self):
        result = link_wsi_to_reports(
            wsi_barcodes=["TCGA-3C-AALI-01Z-00-DX1", "TCGA-3C-AALI-02Z-00-DX2"],
            report_ids=["TCGA-3C-AALI"],
        )
        assert len(result.matched) == 2
        assert {m[2] for m in result.matched} == {"TCGA-3C-AALI"}

    def test_duplicate_reports_for_same_patient_flagged(self):
        result = link_wsi_to_reports(
            wsi_barcodes=["TCGA-3C-AALI-01Z-00-DX1"],
            report_ids=["TCGA-3C-AALI", "TCGA-3C-AALI"],
        )
        assert "TCGA-3C-AALI" in result.duplicate_patient_reports
        assert len(result.duplicate_patient_reports["TCGA-3C-AALI"]) == 2

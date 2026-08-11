from src.data.report_parsing import clean_report_text, split_report_sections


class TestCleanReportText:
    def test_normalizes_crlf_line_endings(self):
        assert clean_report_text("line one\r\nline two\r\n") == "line one\nline two"

    def test_collapses_repeated_whitespace(self):
        assert clean_report_text("tumor   size:    2.5 cm") == "tumor size: 2.5 cm"

    def test_collapses_excess_blank_lines(self):
        result = clean_report_text("DIAGNOSIS:\n\n\n\n\nInvasive carcinoma.")
        assert "\n\n\n" not in result

    def test_strips_leading_and_trailing_whitespace(self):
        assert clean_report_text("   \n  DIAGNOSIS: clear margins.  \n  ") == "DIAGNOSIS: clear margins."

    def test_does_not_alter_wording(self):
        raw = "Dr. Smith reviewed the 2.5 cm. specimen; gr. 2 differentiation noted."
        cleaned = clean_report_text(raw)
        for token in ["Dr.", "2.5 cm.", "gr. 2", "differentiation"]:
            assert token in cleaned

    def test_normalizes_unicode_ocr_artifacts(self):
        # NFKC normalizes compatibility characters (e.g. a full-width or ligature form) to their
        # standard equivalent, the kind of thing OCR sometimes introduces.
        raw = "specimen size: 2ﬁve cm"  # 'fi' ligature standing in for an OCR artifact
        cleaned = clean_report_text(raw)
        assert "ﬁ" not in cleaned


class TestSplitReportSections:
    def test_splits_on_all_caps_headers(self):
        text = (
            "DIAGNOSIS:\n"
            "Invasive ductal carcinoma, grade 2.\n"
            "GROSS DESCRIPTION:\n"
            "Received in formalin, a specimen measuring 3.1 cm.\n"
            "MICROSCOPIC DESCRIPTION:\n"
            "Sections show infiltrating duct carcinoma."
        )
        sections = split_report_sections(text)
        assert list(sections.keys()) == ["DIAGNOSIS", "GROSS DESCRIPTION", "MICROSCOPIC DESCRIPTION"]
        assert "Invasive ductal carcinoma" in sections["DIAGNOSIS"]
        assert "infiltrating duct carcinoma" in sections["MICROSCOPIC DESCRIPTION"]

    def test_header_with_content_on_same_line(self):
        text = "DIAGNOSIS: Invasive ductal carcinoma.\nGROSS DESCRIPTION: A 3 cm mass."
        sections = split_report_sections(text)
        assert sections["DIAGNOSIS"] == "Invasive ductal carcinoma."
        assert sections["GROSS DESCRIPTION"] == "A 3 cm mass."

    def test_no_headers_falls_back_to_single_body_section(self):
        text = "Just a plain unheadered report with no section markers at all."
        sections = split_report_sections(text)
        assert list(sections.keys()) == ["BODY"]
        assert sections["BODY"] == text

    def test_empty_text_yields_no_sections(self):
        assert split_report_sections("") == {}

    def test_preamble_before_first_header_is_preserved(self):
        text = "Patient ID: 12345\nDIAGNOSIS:\nInvasive carcinoma."
        sections = split_report_sections(text)
        assert list(sections.keys())[0] == "PREAMBLE"
        assert "12345" in sections["PREAMBLE"]

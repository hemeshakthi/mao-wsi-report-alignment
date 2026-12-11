from src.data.sentence_segmentation import split_sentences


class TestAbbreviationHandling:
    def test_dr_abbreviation_does_not_split(self):
        # System Specification Section 7 explicitly names "Dr." as a case a naive splitter gets wrong.
        sentences = split_sentences("Dr. Smith diagnosed the patient.")
        assert sentences == ["Dr. Smith diagnosed the patient."]

    def test_cm_abbreviation_does_not_split(self):
        sentences = split_sentences("The mass measured 3 cm. in greatest dimension.")
        assert sentences == ["The mass measured 3 cm. in greatest dimension."]

    def test_gr_abbreviation_does_not_split(self):
        sentences = split_sentences("Specimen weighed 45 gr. on the scale.")
        assert sentences == ["Specimen weighed 45 gr. on the scale."]

    def test_multiple_abbreviations_in_one_sentence(self):
        text = "The specimen weighed 45 gr. and measured 3 cm. in length overall."
        assert split_sentences(text) == [text]

    def test_single_letter_initial_does_not_split(self):
        sentences = split_sentences("Reviewed by J. Smith on admission.")
        assert sentences == ["Reviewed by J. Smith on admission."]


class TestDecimalNumbers:
    def test_decimal_measurement_does_not_split(self):
        sentences = split_sentences("The tumor measured 2.5 cm in greatest dimension.")
        assert sentences == ["The tumor measured 2.5 cm in greatest dimension."]

    def test_multiple_decimals_in_one_sentence(self):
        text = "Dimensions were 2.5 x 1.8 x 0.9 cm on gross examination."
        assert split_sentences(text) == [text]


class TestRealSentenceBoundaries:
    def test_splits_two_genuine_sentences(self):
        text = "The margins were clear. No residual tumor was identified."
        assert split_sentences(text) == [
            "The margins were clear.",
            "No residual tumor was identified.",
        ]

    def test_splits_three_genuine_sentences_with_abbreviations_mixed_in(self):
        text = (
            "Dr. Lee examined the specimen. The mass measured 2.5 cm. in diameter. "
            "No lymphovascular invasion was identified."
        )
        assert split_sentences(text) == [
            "Dr. Lee examined the specimen.",
            "The mass measured 2.5 cm. in diameter.",
            "No lymphovascular invasion was identified.",
        ]

    def test_question_mark_splits(self):
        text = "Is this consistent with malignancy? Further sections were examined."
        assert split_sentences(text) == [
            "Is this consistent with malignancy?",
            "Further sections were examined.",
        ]

    def test_exclamation_splits(self):
        text = "Margins clear! No further action needed."
        assert split_sentences(text) == ["Margins clear!", "No further action needed."]


class TestEdgeCases:
    def test_empty_text_returns_no_sentences(self):
        assert split_sentences("") == []
        assert split_sentences("   ") == []

    def test_single_sentence_no_trailing_period(self):
        assert split_sentences("No residual tumor identified") == ["No residual tumor identified"]

    def test_extra_abbreviations_can_be_supplied(self):
        text = "Consistent with Dept. protocol for grading."
        # "Dept." is not in the default list, so without the extension it would (incorrectly)
        # split into two fragments; with it supplied, it should not.
        assert split_sentences(text, extra_abbreviations=["dept"]) == [text]

    def test_whole_sentence_decomposition_not_atomic_findings(self):
        # System Specification Section 7: whole-sentence decomposition, not sub-sentence/atomic extraction --
        # a single sentence with multiple clauses stays one sentence.
        text = "The tumor is moderately differentiated, invades the muscularis, and margins are clear."
        assert split_sentences(text) == [text]

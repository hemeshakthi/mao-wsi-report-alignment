"""Metadata linking: match TCGA WSI barcodes to TCGA-Reports IDs (System Specification Section 10 sources).

TCGA barcodes start with a fixed structure -- project-tss-participant, e.g. "TCGA-3C-AALI" --
which is the case/patient-level identifier
(https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/). TCGA-Reports (Kefeli et al.)
files are keyed at exactly this granularity. WSI slide filenames carry further sample/portion/
plate/center-like components after it, but their precise sub-format differs between the
standard aliquot-barcode spec and the slide-image-specific barcode convention GDC actually uses
for .svs filenames (e.g. trailing "-DX1" diagnostic-slide suffixes). Rather than assert a
specific structure for those trailing components that this project hasn't independently verified
against real GDC filenames, they are kept as an opaque tuple. Only the first three components --
which are unambiguous and are all patient-level splitting (System Specification Section 11 item 2) actually
needs -- are strictly parsed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

_BARCODE_RE = re.compile(
    r"^(?P<project>TCGA)-(?P<tss>[A-Za-z0-9]{2})-(?P<participant>[A-Za-z0-9]{4})"
    r"(?P<rest>(?:-[A-Za-z0-9]+)*)$"
)


@dataclass(frozen=True)
class TCGABarcode:
    raw: str
    project: str
    tss: str
    participant: str
    extra_components: Tuple[str, ...] = ()  # sample/portion/plate/center-like, unparsed

    @property
    def patient_id(self) -> str:
        """The case/patient-level identifier: project-tss-participant, e.g. 'TCGA-3C-AALI'."""
        return f"{self.project}-{self.tss}-{self.participant}"


def parse_tcga_barcode(barcode: str) -> TCGABarcode:
    match = _BARCODE_RE.match(barcode.strip())
    if not match:
        raise ValueError(f"not a valid TCGA barcode: {barcode!r}")
    rest = match.group("rest")
    extra_components = tuple(c for c in rest.split("-") if c)
    return TCGABarcode(
        raw=barcode,
        project=match.group("project"),
        tss=match.group("tss"),
        participant=match.group("participant"),
        extra_components=extra_components,
    )


def patient_id_from_barcode(barcode: str) -> str:
    return parse_tcga_barcode(barcode).patient_id


@dataclass
class LinkageResult:
    matched: List[tuple[str, str, str]]  # (wsi_barcode, report_id, patient_id)
    unmatched_wsi: List[str]
    unmatched_reports: List[str]
    invalid_wsi_barcodes: List[str]
    invalid_report_ids: List[str]
    duplicate_patient_reports: Dict[str, List[str]]  # patient_id -> >1 report_id, a data-quality flag


def link_wsi_to_reports(wsi_barcodes: Sequence[str], report_ids: Sequence[str]) -> LinkageResult:
    """Match WSI barcodes to report IDs by shared patient_id.

    Malformed barcodes on either side are collected separately rather than raising, since one
    bad identifier in a manifest of thousands should not abort the whole linking pass -- it's a
    data-quality issue to surface, not a hard failure of this stage.
    """
    reports_by_patient: Dict[str, List[str]] = {}
    invalid_report_ids: List[str] = []
    for report_id in report_ids:
        try:
            patient_id = patient_id_from_barcode(report_id)
        except ValueError:
            invalid_report_ids.append(report_id)
            continue
        reports_by_patient.setdefault(patient_id, []).append(report_id)

    duplicate_patient_reports = {
        pid: ids for pid, ids in reports_by_patient.items() if len(ids) > 1
    }

    matched: List[tuple[str, str, str]] = []
    unmatched_wsi: List[str] = []
    invalid_wsi_barcodes: List[str] = []
    matched_patients: set[str] = set()

    for wsi_barcode in wsi_barcodes:
        try:
            patient_id = patient_id_from_barcode(wsi_barcode)
        except ValueError:
            invalid_wsi_barcodes.append(wsi_barcode)
            continue

        report_candidates = reports_by_patient.get(patient_id)
        if not report_candidates:
            unmatched_wsi.append(wsi_barcode)
            continue

        matched.append((wsi_barcode, report_candidates[0], patient_id))
        matched_patients.add(patient_id)

    unmatched_reports = [
        report_id
        for patient_id, ids in reports_by_patient.items()
        if patient_id not in matched_patients
        for report_id in ids
    ]

    return LinkageResult(
        matched=matched,
        unmatched_wsi=unmatched_wsi,
        unmatched_reports=unmatched_reports,
        invalid_wsi_barcodes=invalid_wsi_barcodes,
        invalid_report_ids=invalid_report_ids,
        duplicate_patient_reports=duplicate_patient_reports,
    )

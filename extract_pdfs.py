"""
PDF extraction and metadata-tagging script.

Extracts raw text from each source PDF (via pdfplumber), cleans it, and
writes both a plain-text file and a metadata JSON sidecar into each target
category folder under `data/processed/`. Behavior and output are unchanged
from the original implementation — this pass only improves typing, logging,
and import hygiene.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List

import pdfplumber

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("kiitmate.extract_pdfs")

# Map each PDF → which folder(s) it goes into
PDF_MAP: Dict[str, List[str]] = {
    "KIIT_STUDENT_HANDBOOK.pdf": ["exams", "university", "campus"],
    "KIITEE_2026.pdf": ["admissions", "fees", "placements", "university"],
    "COURSE_CURRICULUM.pdf": ["curriculum"],
    "ACADEMIC_CALENDAR_1st_2nd.pdf": ["calendar"],
    "ACADEMIC_CALENDAR_3rd_4th.pdf": ["calendar"],
    "ACADEMIC_CALENDAR_5th_8th.pdf": ["calendar"],
    "KIIT_NEXUS.pdf": ["community"],
}


def clean_text(text: str) -> str:
    """Strip repeated headers/footers and normalize whitespace."""
    text = re.sub(r"Student Hand Book.*?Page \d+", "", text)  # remove headers
    text = re.sub(r"KIITEE 2026.*?PROSPECTUS", "", text)  # remove headers
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse blank lines
    text = re.sub(r" +", " ", text)  # collapse spaces
    return text.strip()


def extract_pdf(pdf_path: str, output_dir: str, source_name: str) -> None:
    """Extract, clean, and persist text + metadata for a single PDF."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    full_text: List[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(clean_text(text))

    combined = "\n\n".join(full_text)
    stem = Path(pdf_path).stem

    # Save text file
    txt_path = Path(output_dir) / f"{stem}.txt"
    txt_path.write_text(combined, encoding="utf-8")

    # Save metadata JSON
    meta = {
        "source": source_name,
        "category": Path(output_dir).name,
        "university": "KIIT",
        "last_updated": "2025-2026",
        "verified": True,
    }
    (Path(output_dir) / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    logger.info("✓ Extracted: %s → %s", stem, output_dir)


def main() -> None:
    for pdf_file, categories in PDF_MAP.items():
        pdf_path = f"data/raw/{pdf_file}"
        for cat in categories:
            extract_pdf(pdf_path, f"data/processed/{cat}", pdf_file)

    logger.info("✅ All PDFs extracted. Now review each .txt file manually!")


if __name__ == "__main__":
    main()

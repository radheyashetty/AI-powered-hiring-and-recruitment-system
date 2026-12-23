
"""
Usage:
    python debug.py
    python debug.py data/raw_resumes/C001.pdf
    python debug.py data/raw_resumes/C002.pdf --gpa

Shows each resume parsing stage:
PDF text -> anonymized text -> sections found -> parsed fields.

The output is anonymized and is also saved as a .debug.txt file
next to the input PDF.
"""

import json
import sys
from pathlib import Path

from src.parser.pdf_reader import PDFReader
from src.parser.cleaner import TextCleaner
from src.parser.section_extractor import SectionExtractor
from src.parser.resume_parser import ResumeParser
from src.parser.anonymizer import Anonymizer


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # Read command-line arguments.
    args = [arg for arg in sys.argv[1:] if arg != "--gpa"]
    include_gpa = "--gpa" in sys.argv[1:]

    # Use C001.pdf if no resume path is supplied.
    path = Path(
        args[0] if args
        else "data/raw_resumes/c001.pdf"
    )

    # Validate the input path.
    if not path.is_file():
        print(f"ERROR: Resume file not found: {path}")
        print("\nUsage:")
        print("  python debug.py")
        print("  python debug.py data/raw_resumes/C001.pdf")
        print("  python debug.py data/raw_resumes/C002.pdf --gpa")
        sys.exit(1)

    try:
        # Stage 1: Read and clean the PDF.
        raw = PDFReader(str(path)).read()
        clean = TextCleaner().clean(raw)

        # Stage 2: Anonymize the resume.
        anon, candidate_id = Anonymizer().anonymize(clean)

        out = []

        out.append(
            "=== 1. ANONYMIZED TEXT, AS THE PARSER SEES IT "
            "(repr shows hidden line breaks) ==="
        )

        for i, line in enumerate(anon.split("\n")):
            out.append(f"{i:03d} {line!r}")

        # Stage 3: Extract sections.
        extractor = SectionExtractor()
        sections = extractor.extract(anon)

        out.append("\n=== 2. SECTIONS FOUND ===")

        if sections:
            for key, body in sections.items():
                out.append(
                    f"{key}: {len(body.splitlines())} lines"
                )
        else:
            out.append(
                "NONE - no heading matched. "
                "Headings must sit alone on a line."
            )

        missing = [
            key
            for key in SectionExtractor.READABLE
            if key not in sections
        ]

        out.append(
            "Not found: " + (", ".join(missing) or "-")
        )

        warnings = getattr(extractor, "last_warnings", [])
        out.append(
            "\nWarnings: "
            + json.dumps(warnings, indent=2, ensure_ascii=False)
        )

        # Stage 4: Parse the resume.
        out.append("\n=== 3. PARSED RESULT ===")

        result = ResumeParser(
            include_gpa=include_gpa
        ).parse(anon)

        out.append(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            )
        )

        # Stage 5: Identify empty fields.
        out.append("\n=== 4. EMPTY FIELDS ===")

        for key, value in result.items():
            if key in ("parse_warnings", "skill_evidence"):
                continue

            if not value or (
                isinstance(value, dict)
                and not any(value.values())
            ):
                out.append(f"{key}: EMPTY")

        # Print the complete debugging report.
        report = "\n".join(out)
        print(report)

        # Save the report beside the PDF.
        output_path = Path(str(path) + ".debug.txt")
        output_path.write_text(
            report,
            encoding="utf-8"
        )

        print(f"\nDebug report saved to: {output_path}")

    except Exception as exc:
        print(f"\nERROR while processing resume: {exc}")
        raise


if __name__ == "__main__":
    main()

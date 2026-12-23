import hashlib
import re
from typing import Tuple


class Anonymizer:
    """Anonymize personally identifiable information (PII) from candidate resumes."""

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}\b")
    URL_PATTERN = re.compile(r"https?://(?:www\.)?[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?")

    def anonymize(self, text: str, candidate_id: str = None) -> Tuple[str, str]:
        """Redact PII from the text and return (anonymized_text, candidate_id)."""
        if not text:
            return "", candidate_id or "CAND-ANON"

        # Generate a deterministic candidate ID based on text hash if not provided
        if not candidate_id:
            digest = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8].upper()
            candidate_id = f"CAND-{digest}"

        anonymized = text

        # 1. Redact emails
        anonymized = self.EMAIL_PATTERN.sub("[EMAIL_REDACTED]", anonymized)

        # 2. Redact phone numbers
        anonymized = self.PHONE_PATTERN.sub("[PHONE_REDACTED]", anonymized)

        # 3. Redact header candidate name (first non-empty line before section headings)
        lines = anonymized.splitlines()
        clean_lines = []
        name_redacted = False
        for line in lines:
            stripped = line.strip()
            if not name_redacted and stripped and len(stripped.split()) <= 4 and not any(kw in stripped.upper() for kw in ["RESUME", "CV", "ACADEMIC", "SKILLS", "EXPERIENCE", "PROJECT"]):
                clean_lines.append(f"[CANDIDATE_NAME_REDACTED: {candidate_id}]")
                name_redacted = True
            else:
                clean_lines.append(line)

        return "\n".join(clean_lines), candidate_id

import re


class FieldExtractor:

    def clean(self, value):
        value = value.replace("●", "").replace("•", "")
        value = value.replace("\n", " ")
        return re.sub(r"\s+", " ", value).strip()

    def _lines(self, text):
        return [
            self.clean(line)
            for line in (text or "").splitlines()
            if self.clean(line)
        ]

    @staticmethod
    def _value_after_label(line, label):
        return line.split(":", 1)[1].strip() if line.lower().startswith(label.lower()) else ""

    def extract_skills(self, text):

        data = {
            "languages": [],
            "software": []
        }

        lang = re.search(r"Languages:(.*?)(Software:|$)", text, re.S)

        if lang:
            data["languages"] = [
                self.clean(i)
                for i in lang.group(1).split(",")
                if self.clean(i)
            ]

        soft = re.search(r"Software:(.*)", text, re.S)

        if soft:
            data["software"] = [
                self.clean(i)
                for i in soft.group(1).split(",")
                if self.clean(i)
            ]

        return data

    def extract_certifications(self, text):
        certs = []

        lines = self._lines(text)
        for index, line in enumerate(lines):
            match = re.match(r"^(?P<name>.+?)\s*\((?P<issuer>[^()]*)\)\s*$", line)
            if not match:
                continue

            date = ""
            if index + 1 < len(lines) and re.search(r"\d{2}", lines[index + 1]):
                date = lines[index + 1]

            certs.append({
                "name": match.group("name").strip(),
                "issuer": match.group("issuer").strip(),
                "date": date,
            })

        return certs

    def extract_education(self, text):
        lines = self._lines(text)
        while lines and lines[0].lower() in {
            "qualification", "institute", "board / university", "year", "% / cgpa"
        }:
            lines.pop(0)

        entries = []
        row_size = 5
        for index in range(0, len(lines), row_size):
            row = lines[index:index + row_size]
            if len(row) >= 2:
                entries.append({
                    "qualification": row[0],
                    "institute": row[1],
                    "board_or_university": row[2] if len(row) > 2 else "",
                    "year": row[3] if len(row) > 3 else "",
                    "score": row[4] if len(row) > 4 else "",
                })

        if entries:
            return entries

        return [{"details": self.clean(text)}] if self.clean(text) else []

    def _extract_labeled_entries(self, text, start_label):
        entries = []
        current = None
        for line in self._lines(text):
            if line.lower().startswith(start_label.lower()):
                if current:
                    entries.append(current)
                current = {start_label.lower().replace(" ", "_"): self._value_after_label(line, start_label)}
            elif current:
                label_match = re.match(r"^([A-Za-z][A-Za-z ]+):\s*(.*)$", line)
                if label_match:
                    current[label_match.group(1).strip().lower().replace(" ", "_")] = label_match.group(2).strip()
                else:
                    current.setdefault("details", []).append(line)

        if current:
            entries.append(current)
        for entry in entries:
            if "details" in entry:
                entry["details"] = " ".join(entry["details"])
        return entries

    def extract_internships(self, text):
        return self._extract_labeled_entries(text, "Company Name")

    def extract_projects(self, text):
        labeled = self._extract_labeled_entries(text, "Project Title")
        if labeled:
            return labeled

        # Fallback for resumes without explicit 'Project Title:' labels
        entries = []
        current = None
        for line in self._lines(text):
            clean_line = line.strip(" •-*#\t")
            if not clean_line:
                continue
            is_bullet = line.strip().startswith(("-", "•", "*", "–")) or bool(re.match(r"^\d+\.", line.strip()))
            if not is_bullet and len(clean_line) < 80 and not clean_line.endswith("."):
                if current:
                    entries.append(current)
                current = {"project_title": clean_line, "details": []}
            elif current:
                current.setdefault("details", []).append(clean_line)
        if current:
            entries.append(current)
        for entry in entries:
            if isinstance(entry.get("details"), list):
                entry["details"] = " ".join(entry["details"])
        return entries

    def extract_leadership(self, text):
        entries = []
        lines = self._lines(text)
        for index, line in enumerate(lines):
            if re.match(r"^(advisor|head|stme head|scriptwriter|member)\b", line, re.IGNORECASE):
                entry = {"role": line}
                if index + 1 < len(lines) and re.search(r"\d{2}", lines[index + 1]):
                    entry["date"] = lines[index + 1]
                entries.append(entry)
        return entries

    def extract_languages_spoken(self, text):
        match = re.search(r"Languages Spoken:\s*(.*)", text or "", re.IGNORECASE)
        if not match:
            return []

        return [self.clean(language) for language in match.group(1).split(",") if self.clean(language)]

import re


class SectionExtractor:

    HEADINGS = {
        "ACADEMICS": "ACADEMICS",
        "ACADEMIC": "ACADEMICS",
        "EDUCATION": "ACADEMICS",
        "EDUCATIONAL BACKGROUND": "ACADEMICS",
        "QUALIFICATIONS": "ACADEMICS",
        "CERTIFICATIONS": "CERTIFICATIONS",
        "CERTIFICATION": "CERTIFICATIONS",
        "COURSES & CERTIFICATIONS": "CERTIFICATIONS",
        "SKILLS": "SKILLS",
        "TECHNICAL SKILLS": "SKILLS",
        "CORE SKILLS": "SKILLS",
        "KEY SKILLS": "SKILLS",
        "INTERNSHIPS": "INTERNSHIPS",
        "INTERNSHIP": "INTERNSHIPS",
        "WORK EXPERIENCE": "INTERNSHIPS",
        "EXPERIENCE": "INTERNSHIPS",
        "EMPLOYMENT": "INTERNSHIPS",
        "LIVE PROJECTS": "LIVE PROJECTS",
        "PROJECTS": "LIVE PROJECTS",
        "ACADEMIC PROJECTS": "LIVE PROJECTS",
        "PERSONAL PROJECTS": "LIVE PROJECTS",
        "TECHNICAL PROJECTS": "LIVE PROJECTS",
        "KEY PROJECTS": "LIVE PROJECTS",
        "CAPSTONE PROJECTS": "LIVE PROJECTS",
        "COURSE PROJECTS": "LIVE PROJECTS",
        "COURSEWORK PROJECTS": "LIVE PROJECTS",
        "PROJECT WORK": "LIVE PROJECTS",
        "FEATURED PROJECTS": "LIVE PROJECTS",
        "SELECTED PROJECTS": "LIVE PROJECTS",
        "MAJOR PROJECTS": "LIVE PROJECTS",
        "MINI PROJECTS": "LIVE PROJECTS",
        "POSITION OF RESPONSIBILITY": "POSITION OF RESPONSIBILITY",
        "POSITIONS OF RESPONSIBILITY": "POSITION OF RESPONSIBILITY",
        "LEADERSHIP": "POSITION OF RESPONSIBILITY",
        "EXTRACURRICULAR": "POSITION OF RESPONSIBILITY",
        "SOCIAL": "SOCIAL",
        "LANGUAGES": "SOCIAL",
        "LANGUAGES SPOKEN": "SOCIAL",
    }

    READABLE = [
        "ACADEMICS",
        "CERTIFICATIONS",
        "SKILLS",
        "INTERNSHIPS",
        "LIVE PROJECTS",
        "POSITION OF RESPONSIBILITY",
        "SOCIAL",
    ]

    def extract(self, text):
        if not text:
            return {}

        sections = {}

        heading_pattern = "|".join(
            sorted((re.escape(heading) for heading in self.HEADINGS), key=len, reverse=True)
        )
        pattern = re.compile(rf"(?im)^\s*(?P<heading>{heading_pattern})\s*:?[ \t]*$")
        matches = list(pattern.finditer(text))

        for i, match in enumerate(matches):
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            heading = self.HEADINGS[match.group("heading").upper()]
            content = text[start:end].strip()
            if heading in sections:
                sections[heading] = f"{sections[heading]}\n{content}".strip()
            else:
                sections[heading] = content

        return sections

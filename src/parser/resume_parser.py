from src.parser.section_extractor import SectionExtractor
from src.parser.field_extractor import FieldExtractor
from src.parser.github_extractor import GitHubExtractor
from src.parser.fit_scorer import CandidateFitScorer


class ResumeParser:

    def __init__(self, include_gpa: bool = False):
        self.include_gpa = include_gpa
        self.section = SectionExtractor()
        self.field = FieldExtractor()
        self.github = GitHubExtractor()

    def parse(self, text, github_url=None, job_description=None):

        sections = self.section.extract(text)
        resolved_github_url = github_url or self.github.extract_url_from_text(text)

        candidate = {
            "education": {},
            "skills": {},
            "certifications": [],
            "internships": [],
            "projects": [],
            "leadership": [],
            "languages_spoken": [],
            "github": {
                "username": None,
                "profile_url": None,
                "bio": "",
                "skills": [],
                "abilities": [],
                "repositories": [],
                "evidence": [],
                "job_compatibility": {
                    "score": 0.0,
                    "matched_skills": [],
                    "missing_skills": [],
                },
            },
        }

        if "SKILLS" in sections:
            candidate["skills"] = self.field.extract_skills(
                sections["SKILLS"]
            )

        if "CERTIFICATIONS" in sections:
            candidate["certifications"] = self.field.extract_certifications(
                sections["CERTIFICATIONS"]
            )

        if "ACADEMICS" in sections:
            candidate["education"] = self.field.extract_education(sections["ACADEMICS"])

        if "INTERNSHIPS" in sections:
            candidate["internships"] = self.field.extract_internships(sections["INTERNSHIPS"])

        if "LIVE PROJECTS" in sections:
            candidate["projects"] = self.field.extract_projects(sections["LIVE PROJECTS"])

        if "POSITION OF RESPONSIBILITY" in sections:
            candidate["leadership"] = self.field.extract_leadership(
                sections["POSITION OF RESPONSIBILITY"]
            )

        if "SOCIAL" in sections:
            candidate["languages_spoken"] = self.field.extract_languages_spoken(
                sections["SOCIAL"]
            )

        if resolved_github_url:
            candidate["github"] = self.github.extract(
                resolved_github_url,
                job_description=job_description,
            )

        candidate["fit"] = CandidateFitScorer.score(candidate, job_description)

        return candidate

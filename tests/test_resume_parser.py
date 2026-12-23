import unittest
from unittest.mock import patch

from src.parser.github_extractor import GitHubExtractor
from src.parser.resume_parser import ResumeParser


class ResumeParserTests(unittest.TestCase):
    def test_extracts_all_supported_resume_sections(self):
        text = """ACADEMICS
Qualification
Institute
Board / University
Year
% / CGPA
MBA.Tech
Example Institute
Example University
2025
3.79/4
CERTIFICATIONS
Python Certificate (Example)
2024
SKILLS
Languages: Python, SQL
Software: Git
INTERNSHIPS
Company Name: Example Corp
Duration: 2024
LIVE PROJECTS
Project Title: Example Project
Role: Developer
POSITION OF RESPONSIBILITY
Head of Technology
2024
SOCIAL
Languages Spoken: English (Professional)
"""

        candidate = ResumeParser().parse(text)

        self.assertEqual(candidate["education"][0]["qualification"], "MBA.Tech")
        self.assertEqual(len(candidate["certifications"]), 1)
        self.assertEqual(len(candidate["internships"]), 1)
        self.assertEqual(len(candidate["projects"]), 1)
        self.assertEqual(len(candidate["leadership"]), 1)
        self.assertEqual(candidate["languages_spoken"], ["English (Professional)"])

    def test_github_url_validation_and_job_terms(self):
        self.assertEqual(GitHubExtractor._extract_username("https://example.com/alice"), None)
        self.assertEqual(
            GitHubExtractor._extract_job_keywords(
                "We need a Python and SQL engineer with machine learning skills."
            ),
            ["machine learning", "python", "sql"],
        )

    def test_fit_score_uses_resume_evidence_and_reports_gaps(self):
        candidate = ResumeParser().parse(
            "SKILLS\nLanguages: Python\n"
            "LIVE PROJECTS\nProject Title: Forecasting\n"
            "Description: Built a Python analytics model",
            job_description="Python, SQL, and machine learning required",
        )

        fit = candidate["fit"]
        self.assertEqual(fit["matched_skills"], ["python"])
        self.assertEqual(fit["missing_skills"], ["machine learning", "sql"])
        self.assertIn("python", fit["evidence_skills"])
        self.assertFalse(fit["fairness"]["protected_attributes_used"])
        self.assertIn("project_experience", fit["score_breakdown"])

    @patch("src.parser.github_extractor.urlopen")
    def test_extracts_github_url_from_resume_text_when_not_separate_input(self, mock_urlopen):
        class MockResponse:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                import json
                return json.dumps(self.payload).encode("utf-8")

        profile_payload = {
            "login": "alice-dev",
            "name": "Alice Developer",
            "bio": "Python ML engineer",
            "html_url": "https://github.com/alice-dev"
        }
        repos_payload = [
            {
                "name": "ml-pipeline",
                "description": "Production ML pipeline",
                "language": "Python",
                "topics": ["machine-learning", "python"],
                "html_url": "https://github.com/alice-dev/ml-pipeline",
                "languages_url": "https://api.github.com/repos/alice-dev/ml-pipeline/languages"
            }
        ]

        def side_effect(url, *args, **kwargs):
            request_url = str(url.full_url if hasattr(url, "full_url") else url)
            if request_url.endswith("/users/alice-dev"):
                return MockResponse(profile_payload)
            if request_url.endswith("/users/alice-dev/repos"):
                return MockResponse(repos_payload)
            if "ml-pipeline/languages" in request_url:
                return MockResponse({"Python": 100})
            raise AssertionError(f"Unexpected URL: {request_url}")

        mock_urlopen.side_effect = side_effect

        candidate = ResumeParser().parse(
            "SOCIAL\nGitHub: https://github.com/alice-dev\nSKILLS\nLanguages: Python",
            job_description="Python and machine learning engineer",
        )

        self.assertEqual(candidate["github"]["username"], "alice-dev")
        self.assertIn("python", candidate["github"]["skills"])
        self.assertIn("machine learning", candidate["github"]["abilities"])


if __name__ == "__main__":
    unittest.main()

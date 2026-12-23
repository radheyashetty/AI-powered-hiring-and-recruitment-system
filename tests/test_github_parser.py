import unittest
from unittest.mock import patch

from src.parser.resume_parser import ResumeParser


class GitHubCompatibilityTests(unittest.TestCase):
    @patch("src.parser.github_extractor.urlopen")
    def test_resume_parser_extracts_github_skills_and_job_fit(self, mock_urlopen):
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
            "bio": "Python ML engineer building data products",
            "html_url": "https://github.com/alice-dev"
        }

        repos_payload = [
            {
                "name": "ml-pipeline",
                "description": "Production ML pipeline for forecasting",
                "language": "Python",
                "topics": ["machine-learning", "python", "mlops"],
                "html_url": "https://github.com/alice-dev/ml-pipeline",
                "languages_url": "https://api.github.com/repos/alice-dev/ml-pipeline/languages"
            },
            {
                "name": "sql-warehouse",
                "description": "ETL and analytics warehouse",
                "language": "SQL",
                "topics": ["sql", "analytics"],
                "html_url": "https://github.com/alice-dev/sql-warehouse",
                "languages_url": "https://api.github.com/repos/alice-dev/sql-warehouse/languages"
            }
        ]

        languages_payload = {"Python": 100, "SQL": 30}

        def side_effect(url, *args, **kwargs):
            request_url = str(url.full_url if hasattr(url, "full_url") else url)

            if "users/alice-dev" in request_url and not "/repos" in request_url:
                return MockResponse(profile_payload)
            if "/repos" in request_url:
                return MockResponse(repos_payload)
            if "/languages" in request_url:
                return MockResponse(languages_payload)
            raise AssertionError(f"Unexpected URL: {request_url}")

        mock_urlopen.side_effect = side_effect

        parser = ResumeParser()
        candidate = parser.parse(
            "SKILLS\nLanguages: Python, SQL\nSoftware: Git, VS Code",
            github_url="https://github.com/alice-dev",
            job_description="We are looking for a Python, SQL, and machine learning engineer with data analysis skills."
        )

        github = candidate["github"]
        self.assertIn("skills", github)
        self.assertIn("python", github["skills"])
        self.assertIn("sql", github["skills"])
        self.assertGreaterEqual(github["job_compatibility"]["score"], 0)
        self.assertIn("machine learning", github["abilities"])
        self.assertTrue(github["evidence"])

    @patch("src.parser.github_extractor.urlopen")
    def test_archived_and_forked_repositories_are_not_used_as_evidence(self, mock_urlopen):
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

        def side_effect(url, *args, **kwargs):
            request_url = str(url.full_url if hasattr(url, "full_url") else url)
            if request_url.endswith("/users/test-user"):
                return MockResponse({"login": "test-user", "bio": ""})
            return MockResponse([
                {"name": "forked-python", "language": "Python", "fork": True},
                {"name": "old-sql", "language": "SQL", "archived": True},
            ])

        mock_urlopen.side_effect = side_effect
        github = ResumeParser().parse("", github_url="https://github.com/test-user")["github"]

        self.assertEqual(github["skills"], [])
        self.assertEqual(github["repositories"], [])

    @patch("src.parser.github_extractor.urlopen")
    def test_private_repository_failsafe_detected(self, mock_urlopen):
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

        def side_effect(url, *args, **kwargs):
            request_url = str(url.full_url if hasattr(url, "full_url") else url)
            if request_url.endswith("/users/private-user"):
                return MockResponse({"login": "private-user", "bio": "", "public_repos": 1, "total_private_repos": 2})
            return MockResponse([
                {"name": "secret-fintech-core", "language": "Go", "private": True, "description": "Proprietary core"},
                {"name": "public-docs", "language": "Markdown", "private": False, "description": "Open docs"},
            ])

        mock_urlopen.side_effect = side_effect
        github = ResumeParser().parse("", github_url="https://github.com/private-user")["github"]

        self.assertTrue(github["has_private_repos"])
        self.assertIn("secret-fintech-core", github["private_repos"])
        self.assertTrue(any(r.get("is_private") for r in github["repositories"]))
        self.assertIn("private repository(s) detected", github["notice"].lower())


if __name__ == "__main__":
    unittest.main()

import json
from unittest.mock import patch

from src.parser.resume_parser import ResumeParser


class MockResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


profile_payload = {
    "login": "alice-dev",
    "name": "Alice Developer",
    "bio": "Python ML engineer building data products",
    "html_url": "https://github.com/alice-dev",
}

repos_payload = [
    {
        "name": "ml-pipeline",
        "description": "Production ML pipeline for forecasting",
        "language": "Python",
        "topics": ["machine-learning", "python", "mlops"],
        "html_url": "https://github.com/alice-dev/ml-pipeline",
        "languages_url": "https://api.github.com/repos/alice-dev/ml-pipeline/languages",
    },
    {
        "name": "sql-warehouse",
        "description": "ETL and analytics warehouse",
        "language": "SQL",
        "topics": ["sql", "analytics"],
        "html_url": "https://github.com/alice-dev/sql-warehouse",
        "languages_url": "https://api.github.com/repos/alice-dev/sql-warehouse/languages",
    },
]

languages_payload = {"Python": 100, "SQL": 30}

def side_effect(url, *args, **kwargs):
    request_url = str(url.full_url if hasattr(url, "full_url") else url)
    if "users/alice-dev" in request_url and "/repos" not in request_url:
        return MockResponse(profile_payload)
    if "/repos" in request_url:
        return MockResponse(repos_payload)
    if "/languages" in request_url:
        return MockResponse(languages_payload)
    raise AssertionError(f"Unexpected URL: {request_url}")

with patch("src.parser.github_extractor.urlopen") as mock_urlopen:
    mock_urlopen.side_effect = side_effect
    parser = ResumeParser()
    candidate = parser.parse(
        "SKILLS\nLanguages: Python, SQL\nSoftware: Git, VS Code",
        github_url="https://github.com/alice-dev",
        job_description="We are looking for a Python, SQL, and machine learning engineer with data analysis skills.",
    )
    github = candidate["github"]
    assert "python" in github["skills"]
    assert "sql" in github["skills"]
    assert "machine learning" in github["abilities"]
    assert github["job_compatibility"]["score"] >= 0
    print("GitHub feature verified:", github["skills"], github["abilities"], github["job_compatibility"])

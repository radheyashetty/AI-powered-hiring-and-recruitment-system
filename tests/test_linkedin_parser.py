import unittest
from src.parser.linkedin_extractor import LinkedInExtractor


class LinkedInExtractorTests(unittest.TestCase):

    def test_extract_url_from_text(self):
        text_with_full_url = "Reach me at https://www.linkedin.com/in/alex-kumar or email me."
        self.assertEqual(
            LinkedInExtractor.extract_url_from_text(text_with_full_url),
            "https://www.linkedin.com/in/alex-kumar"
        )

        text_with_short_url = "Portfolio: linkedin.com/in/sarah-connor | GitHub: github.com/sarah"
        self.assertEqual(
            LinkedInExtractor.extract_url_from_text(text_with_short_url),
            "https://www.linkedin.com/in/sarah-connor"
        )

        text_without_linkedin = "No link here, just text."
        self.assertIsNone(LinkedInExtractor.extract_url_from_text(text_without_linkedin))

    def test_extract_username(self):
        self.assertEqual(
            LinkedInExtractor._extract_username("https://www.linkedin.com/in/dev-lead-42/"),
            "dev-lead-42"
        )
        self.assertEqual(
            LinkedInExtractor._extract_username("https://linkedin.com/in/priya_patel"),
            "priya_patel"
        )
        self.assertIsNone(LinkedInExtractor._extract_username("https://google.com/search"))

    def test_extract_from_dict_structured_profile(self):
        sample_profile = {
            "profile_url": "https://www.linkedin.com/in/dev-lead-42",
            "name": "Dev Lead",
            "headline": "Senior Machine Learning Engineer & Cloud Architect",
            "summary": "Building scalable Python and SQL data systems with AWS and Docker.",
            "skills": ["Python", "SQL", "Docker", "Kubernetes", "PyTorch"],
            "experiences": [
                {
                    "title": "Lead ML Engineer",
                    "company": "Tech Corp",
                    "duration": "2021 - Present",
                    "description": "Architected deep learning classification models and automated CI/CD pipelines.",
                }
            ],
            "education": [
                {
                    "institution": "University of Technology",
                    "degree": "B.Tech Computer Science",
                    "dates": "2017 - 2021",
                }
            ],
            "certifications": [
                {
                    "name": "AWS Certified Solutions Architect",
                    "issuer": "Amazon Web Services",
                    "date": "2022",
                }
            ]
        }

        job_description = "Seeking a Python ML engineer experienced in Docker, AWS, and SQL."
        result = LinkedInExtractor.extract_from_dict(sample_profile, job_description=job_description)

        self.assertEqual(result["username"], "dev-lead-42")
        self.assertIn("python", result["skills"])
        self.assertIn("sql", result["skills"])
        self.assertIn("cloud & devops", result["skills"])
        self.assertIn("machine learning", result["abilities"])

        # Check job compatibility
        compat = result["job_compatibility"]
        self.assertGreater(compat["score"], 50.0)
        self.assertIn("python", compat["matched_skills"])
        self.assertIn("sql", compat["matched_skills"])

        # Check evidence list
        self.assertTrue(len(result["evidence"]) > 0)
        evidence_sources = {e["source"] for e in result["evidence"]}
        self.assertIn("explicit_skills", evidence_sources)
        self.assertIn("experience", evidence_sources)
        self.assertIn("headline", evidence_sources)

    def test_graceful_handling_when_no_session_provided(self):
        result = LinkedInExtractor.extract("https://www.linkedin.com/in/someuser")
        self.assertEqual(result["username"], "someuser")
        self.assertEqual(result["skills"], [])
        self.assertEqual(result["job_compatibility"]["score"], 0.0)


if __name__ == "__main__":
    unittest.main()

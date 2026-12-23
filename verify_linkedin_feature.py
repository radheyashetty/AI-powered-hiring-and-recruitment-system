"""Verification script for the LinkedInExtractor module."""
import json
from src.parser.linkedin_extractor import LinkedInExtractor

# 1. Test URL extraction
sample_resume_header = (
    "Jane Doe | Senior Data Analyst\n"
    "Email: jane.doe@example.com | Phone: +1 555-0199\n"
    "LinkedIn: https://www.linkedin.com/in/janedoe-analytics\n"
    "GitHub: https://github.com/janedoe\n"
)

detected_url = LinkedInExtractor.extract_url_from_text(sample_resume_header)
print(f"[+] Detected LinkedIn URL: {detected_url}")
assert detected_url == "https://www.linkedin.com/in/janedoe-analytics"

# 2. Test Structured Profile Enrichment (as parsed from scraper / session payload)
mock_scraped_data = {
    "profile_url": detected_url,
    "headline": "Lead Data Analyst at FinTech Co | Python | SQL | Power BI",
    "summary": "Experienced in building analytics dashboards, ETL pipelines, and machine learning models.",
    "skills": ["Python", "SQL", "Power BI", "Tableau", "Git"],
    "experiences": [
        {
            "title": "Lead Data Analyst",
            "company": "FinTech Co",
            "duration": "2022 - Present",
            "description": "Developed predictive models and automated daily reporting with Python and SQL.",
        }
    ],
    "education": [
        {
            "institution": "State University",
            "degree": "B.S. in Information Systems",
            "dates": "2018 - 2022",
        }
    ],
    "certifications": [
        {
            "name": "Microsoft Certified: Power BI Data Analyst Associate",
            "issuer": "Microsoft",
            "date": "2023",
        }
    ],
}

target_job_description = "Looking for a Data Analyst skilled in Python, SQL, and Power BI."

result = LinkedInExtractor.extract(mock_scraped_data, job_description=target_job_description)

print(f"[+] Candidate Username: {result['username']}")
print(f"[+] Extracted Skills: {result['skills']}")
print(f"[+] Extracted Abilities: {result['abilities']}")
print(f"[+] Job Compatibility Score: {result['job_compatibility']['score']}%")
print(f"[+] Matched Skills: {result['job_compatibility']['matched_skills']}")
print(f"[+] Evidence Count: {len(result['evidence'])}")

assert "python" in result["skills"]
assert "sql" in result["skills"]
assert "data analysis" in result["abilities"]
assert result["job_compatibility"]["score"] >= 80.0

print("\n LinkedIn Extractor verification PASSED!")

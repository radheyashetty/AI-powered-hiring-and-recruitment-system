import re

from src.parser.github_extractor import GitHubExtractor


class CandidateFitScorer:
    """Score job fit from job-relevant evidence only."""

    PROTECTED_FIELDS = {
        "name", "first_name", "last_name", "gender", "age", "date_of_birth",
        "photo", "religion", "race", "ethnicity", "nationality", "marital_status",
        "address", "postcode", "zip_code", "disability",
    }

    @classmethod
    def _normalise(cls, value):
        return GitHubExtractor._normalize_text(str(value))

    @classmethod
    def _skill_terms(cls, candidate):
        skills = candidate.get("skills", {}) or {}
        terms = set()
        for group in ("languages", "software"):
            for skill in skills.get(group, []) or []:
                terms.add(cls._normalise(skill))
        for skill in candidate.get("github", {}).get("skills", []) or []:
            terms.add(cls._normalise(skill))
        return {term for term in terms if term}

    @classmethod
    def _evidence_text(cls, candidate):
        evidence = []
        for group in ("internships", "projects", "certifications", "leadership"):
            for entry in candidate.get(group, []) or []:
                if isinstance(entry, dict):
                    evidence.extend(str(value) for value in entry.values())
                else:
                    evidence.append(str(entry))
        return cls._normalise(" ".join(evidence))

    @classmethod
    def _job_skills(cls, job_description):
        return set(GitHubExtractor._extract_job_keywords(job_description))

    @classmethod
    def _contains_term(cls, text, term):
        normalized_term = cls._normalise(term)
        return bool(normalized_term and re.search(rf"\b{re.escape(normalized_term)}\b", text))

    @classmethod
    def score(cls, candidate, job_description):
        if not job_description:
            return cls.empty_result()

        required_skills = cls._job_skills(job_description)
        candidate_skills = cls._skill_terms(candidate)
        matched_skills = sorted(
            skill for skill in required_skills
            if cls._contains_term(" ".join(candidate_skills), skill)
        )
        missing_skills = sorted(required_skills - set(matched_skills))
        skill_score = (len(matched_skills) / len(required_skills) * 100) if required_skills else 0.0

        evidence_text = cls._evidence_text(candidate)
        matched_evidence = sorted(
            skill for skill in required_skills
            if cls._contains_term(evidence_text, skill)
        )
        evidence_score = (len(matched_evidence) / len(required_skills) * 100) if required_skills else 0.0

        github_score = candidate.get("github", {}).get("job_compatibility", {}).get("score", 0.0)
        project_score = min(100.0, len(candidate.get("projects", []) or []) * 25.0)
        experience_score = min(100.0, len(candidate.get("internships", []) or []) * 35.0)
        supporting_score = min(100.0, (len(candidate.get("certifications", []) or []) * 20.0) + (len(candidate.get("education", []) or []) * 20.0))

        breakdown = {
            "skill_coverage": round(skill_score, 1),
            "relevant_evidence": round(evidence_score, 1),
            "project_experience": round(project_score, 1),
            "internship_experience": round(experience_score, 1),
            "education_certifications": round(supporting_score, 1),
            "github_evidence": round(float(github_score or 0.0), 1),
        }
        score = round(
            breakdown["skill_coverage"] * 0.35
            + breakdown["relevant_evidence"] * 0.25
            + breakdown["project_experience"] * 0.15
            + breakdown["internship_experience"] * 0.10
            + breakdown["education_certifications"] * 0.10
            + breakdown["github_evidence"] * 0.05,
            1,
        )

        if missing_skills:
            decision = "needs_review"
        elif score >= 75:
            decision = "strong_match"
        elif score >= 50:
            decision = "potential_match"
        else:
            decision = "weak_match"

        return {
            "score": max(0.0, min(100.0, score)),
            "decision": decision,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "evidence_skills": matched_evidence,
            "score_breakdown": breakdown,
            "fairness": {
                "excluded_fields": sorted(cls.PROTECTED_FIELDS),
                "protected_attributes_used": False,
                "github_is_supporting_evidence": True,
            },
        }

    @staticmethod
    def empty_result():
        return {
            "score": 0.0,
            "decision": "not_scored",
            "matched_skills": [],
            "missing_skills": [],
            "evidence_skills": [],
            "score_breakdown": {},
            "fairness": {
                "excluded_fields": sorted(CandidateFitScorer.PROTECTED_FIELDS),
                "protected_attributes_used": False,
                "github_is_supporting_evidence": True,
            },
        }

import os
import re
from typing import List, Union, Dict, Any, Optional
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class MiniLMEmbedder:
    """Generate dense semantic embeddings using all-MiniLM-L6-v2 and perform fair candidate matching."""

    DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
    _model_instance = None

    # Demographics and personally identifiable attributes to exclude for bias mitigation
    PROTECTED_ATTRIBUTES = {
        "name", "first_name", "last_name", "gender", "age", "date_of_birth",
        "photo", "religion", "race", "ethnicity", "nationality", "marital_status",
        "address", "phone", "email", "postcode", "zip_code", "disability",
    }

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, lazy_load: bool = True):
        self.model_name = model_name
        if not lazy_load:
            self._load_model()

    @classmethod
    def get_model(cls, model_name: str = DEFAULT_MODEL_NAME):
        """Singleton model loader to ensure the transformer model is only loaded once in memory."""
        if cls._model_instance is None:
            from sentence_transformers import SentenceTransformer
            cls._model_instance = SentenceTransformer(model_name)
        return cls._model_instance

    def _load_model(self):
        return self.get_model(self.model_name)

    @classmethod
    def build_candidate_profile_text(cls, candidate: Dict[str, Any]) -> str:
        """Synthesize candidate profile into a demographic-free semantic representation.

        Explicitly excludes names, contact details, photos, and demographic proxies.
        Combines skills, projects, internships, education, certifications, and developer signals.
        """
        if not isinstance(candidate, dict):
            return str(candidate or "")

        parts: List[str] = []

        # 1. Technical & Soft Skills
        skills = candidate.get("skills", {})
        if isinstance(skills, dict):
            langs = skills.get("languages", [])
            softs = skills.get("software", [])
            if langs:
                parts.append(f"Programming Languages: {', '.join(str(s) for s in langs)}")
            if softs:
                parts.append(f"Software & Frameworks: {', '.join(str(s) for s in softs)}")
        elif isinstance(skills, list):
            parts.append(f"Skills: {', '.join(str(s) for s in skills)}")

        # 2. Internships & Work Experience
        internships = candidate.get("internships", [])
        if isinstance(internships, list) and internships:
            exp_texts = []
            for item in internships:
                if isinstance(item, dict):
                    role = item.get("role", "")
                    details = item.get("details", item.get("description", ""))
                    proj_title = item.get("project_title", "")
                    exp_texts.append(f"{role} - {proj_title}. {details}".strip(" -."))
                else:
                    exp_texts.append(str(item))
            if exp_texts:
                parts.append("Work Experience: " + " | ".join(exp_texts))

        # 3. Live Projects
        projects = candidate.get("projects", [])
        if isinstance(projects, list) and projects:
            proj_texts = []
            for proj in projects:
                if isinstance(proj, dict):
                    title = proj.get("project_title", "")
                    env = proj.get("environment", proj.get("technologies", ""))
                    desc = proj.get("description", proj.get("details", ""))
                    proj_texts.append(f"Project: {title}. Technologies: {env}. Details: {desc}".strip())
                else:
                    proj_texts.append(str(proj))
            if proj_texts:
                parts.append("Projects: " + " | ".join(proj_texts))

        # 4. Certifications
        certs = candidate.get("certifications", [])
        if isinstance(certs, list) and certs:
            cert_names = []
            for cert in certs:
                if isinstance(cert, dict):
                    cert_names.append(cert.get("name", ""))
                else:
                    cert_names.append(str(cert))
            valid_certs = [c for c in cert_names if c]
            if valid_certs:
                parts.append(f"Certifications: {', '.join(valid_certs)}")

        # 5. Education (degrees / fields, stripping specific personal identity)
        education = candidate.get("education", [])
        if isinstance(education, list) and education:
            edu_texts = []
            for edu in education:
                if isinstance(edu, dict):
                    qual = edu.get("qualification", edu.get("degree", ""))
                    field = edu.get("field_of_study", "")
                    if qual or field:
                        edu_texts.append(f"{qual} {field}".strip())
            if edu_texts:
                parts.append(f"Education: {', '.join(edu_texts)}")

        # 6. External Developer Evidence (GitHub / LinkedIn)
        gh = candidate.get("github", {})
        if isinstance(gh, dict):
            gh_skills = gh.get("skills", [])
            gh_abilities = gh.get("abilities", [])
            if gh_skills:
                parts.append(f"Verified Code Skills: {', '.join(gh_skills)}")
            if gh_abilities:
                parts.append(f"Technical Competencies: {', '.join(gh_abilities)}")

        combined_text = "\n".join(parts)
        # Normalize whitespace
        return re.sub(r"\s+", " ", combined_text).strip()

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate normalized 384-dimensional embeddings.

        Normalizing vectors allows cosine similarity to be computed via dot product.
        """
        model = self._load_model()
        is_single = isinstance(texts, str)
        input_list = [texts] if is_single else texts

        # Filter empty strings safely
        clean_inputs = [t if str(t).strip() else "empty profile" for t in input_list]
        embeddings = model.encode(clean_inputs, normalize_embeddings=True, show_progress_bar=False)

        return embeddings[0] if is_single else embeddings

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two normalized vectors (returns 0.0 - 100.0%)."""
        dot_product = float(np.dot(vec_a, vec_b))
        # Clamp to [0.0, 1.0] for safety against slight floating point inaccuracies
        similarity = max(0.0, min(1.0, dot_product))
        return round(similarity * 100.0, 2)

    def match_candidate_to_job(
        self,
        candidate_data: Union[dict, str],
        job_description: str,
    ) -> Dict[str, Any]:
        """Compute semantic match score and section breakdown between candidate and job description."""
        if not job_description or not str(job_description).strip():
            return {
                "semantic_score": 0.0,
                "candidate_embedding": None,
                "job_embedding": None,
                "breakdown": {},
                "profile_text_used": "",
            }

        if isinstance(candidate_data, dict):
            profile_text = self.build_candidate_profile_text(candidate_data)
        else:
            profile_text = str(candidate_data or "").strip()

        # Generate embeddings
        cand_emb = self.encode(profile_text)
        job_emb = self.encode(job_description)

        overall_score = self.cosine_similarity(cand_emb, job_emb)

        # Section-specific granular semantic scores
        breakdown = {}
        if isinstance(candidate_data, dict):
            # Skills semantic score
            skills = candidate_data.get("skills", {})
            skills_str = ", ".join(
                (skills.get("languages", []) if isinstance(skills, dict) else []) +
                (skills.get("software", []) if isinstance(skills, dict) else [])
            )
            if skills_str:
                skills_emb = self.encode(skills_str)
                breakdown["skills_similarity"] = self.cosine_similarity(skills_emb, job_emb)

            # Experience semantic score
            exp = candidate_data.get("internships", [])
            if exp:
                exp_str = " ".join(
                    f"{e.get('role', '')} {e.get('details', '')}" for e in exp if isinstance(e, dict)
                )
                if exp_str:
                    exp_emb = self.encode(exp_str)
                    breakdown["experience_similarity"] = self.cosine_similarity(exp_emb, job_emb)

            # Projects semantic score
            projects = candidate_data.get("projects", [])
            if projects:
                proj_str = " ".join(
                    f"{p.get('project_title', '')} {p.get('description', '')}" for p in projects if isinstance(p, dict)
                )
                if proj_str:
                    proj_emb = self.encode(proj_str)
                    breakdown["projects_similarity"] = self.cosine_similarity(proj_emb, job_emb)

        return {
            "semantic_score": overall_score,
            "candidate_embedding": cand_emb.tolist(),
            "job_embedding": job_emb.tolist(),
            "breakdown": breakdown,
            "profile_text_used": profile_text,
            "embedding_dim": len(cand_emb),
        }

    def rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        job_description: str,
    ) -> List[Dict[str, Any]]:
        """Rank a batch of candidates against a target job description by semantic similarity."""
        if not candidates or not job_description:
            return []

        ranked_results = []
        for cand in candidates:
            match_res = self.match_candidate_to_job(cand, job_description)
            ranked_results.append({
                "candidate": cand,
                "semantic_score": match_res["semantic_score"],
                "breakdown": match_res["breakdown"],
            })

        # Sort descending by score
        ranked_results.sort(key=lambda x: x["semantic_score"], reverse=True)
        return ranked_results

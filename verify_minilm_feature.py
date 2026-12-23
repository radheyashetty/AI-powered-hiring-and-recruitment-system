"""Verification script for the MiniLM Embedder and Semantic Matcher."""
from src.embeddings.minilm_embedder import MiniLMEmbedder

print("[+] Initializing MiniLMEmbedder (all-MiniLM-L6-v2)...")
embedder = MiniLMEmbedder()

# 1. Test Candidate Data
sample_candidate = {
    "name": "Jane Doe (Demographic - To Be Excluded)",
    "gender": "Female (Demographic - To Be Excluded)",
    "skills": {
        "languages": ["Python", "SQL", "R"],
        "software": ["PyTorch", "Git", "Docker", "VS Code"],
    },
    "internships": [
        {
            "role": "Machine Learning Intern",
            "project_title": "Demand Forecasting Pipeline",
            "details": "Engineered time-series forecasting models using Python and Scikit-learn.",
        }
    ],
    "projects": [
        {
            "project_title": "Automated Medical Diagnosis",
            "environment": "Python, PyTorch",
            "description": "Trained convolutional neural network on chest X-ray scans.",
        }
    ],
    "certifications": [
        {"name": "Deep Learning Specialization", "issuer": "DeepLearning.AI"}
    ],
}

# 2. Test Anonymized Semantic Profile Text
profile_text = embedder.build_candidate_profile_text(sample_candidate)
print(f"\n[+] Anonymized Profile Representation:\n{profile_text}\n")
assert "Jane Doe" not in profile_text, "Demographic leak: Name found!"
assert "Female" not in profile_text, "Demographic leak: Gender found!"
assert "Python" in profile_text
assert "Demand Forecasting Pipeline" in profile_text

# 3. Test Semantic Matching Against Job Descriptions
job_ml = "Looking for a Machine Learning Engineer experienced with Python, PyTorch, and deep learning."
job_marketing = "Experienced Creative Director for fashion advertising and influencer brand campaigns."

result_ml = embedder.match_candidate_to_job(sample_candidate, job_ml)
result_mkt = embedder.match_candidate_to_job(sample_candidate, job_marketing)

print(f"[+] Semantic Score (ML Engineer JD): {result_ml['semantic_score']}%")
print(f"[+] Section Breakdown: {result_ml['breakdown']}")
print(f"[+] Semantic Score (Fashion Director JD): {result_mkt['semantic_score']}%")
print(f"[+] Embedding Dimensions: {result_ml['embedding_dim']}")

assert result_ml["embedding_dim"] == 384
assert result_ml["semantic_score"] > result_mkt["semantic_score"], "Semantic match failed relative check!"
assert result_ml["semantic_score"] >= 55.0, "Expected high semantic score for relevant ML role"

print("\n MiniLM Semantic Matcher verification PASSED!")

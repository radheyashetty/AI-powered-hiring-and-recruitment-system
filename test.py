"""CPU smoke test for MiniLM."""
from src.embedder import CandidateEmbedder


resumes = [
    "B.Tech Computer Science student from IIT Delhi. Skills: Python, Machine Learning, PyTorch, SQL, Data Structures.",
    "B.Tech Information Technology student from Tier-3 College. Skills: Java, HTML, CSS, JavaScript, MySQL."
]

if __name__ == "__main__":
    encoder = CandidateEmbedder(device="cpu")
    vectors = encoder.encode(resumes)
    assert vectors.shape == (2, 384)
    print(f"MiniLM embedding shape: {vectors.shape}")
    print(f"Cosine similarity: {vectors[0] @ vectors[1]:.4f}")

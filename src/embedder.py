"""Batch-oriented MiniLM helpers for the FairHire demo."""

from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings.minilm_embedder import MiniLMEmbedder


class CandidateEmbedder:
    def __init__(self, model_type="minilm", device="cpu"):
        if model_type != "minilm":
            raise ValueError("Only MiniLM is supported.")
        self.device = device
        self.model = MiniLMEmbedder.get_model()

    def encode(self, texts, batch_size=32):
        """Always return a matrix, including for a single input."""
        return self.model.encode(
            [texts] if isinstance(texts, str) else texts,
            device=self.device,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )

    def compare(self, text_a, text_b):
        """Cosine similarity between two texts. Returns float in [-1, 1]."""
        return float(cosine_similarity(self.encode(text_a), self.encode(text_b))[0][0])

    def rank(self, query, candidates):
        """Score each candidate against a query. Returns list of floats."""
        q = self.encode(query)
        c = self.encode(candidates)
        return cosine_similarity(q, c)[0].tolist()

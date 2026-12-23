"""Cache MiniLM for offline use with python -m scripts.download_models."""

from src.embeddings.minilm_embedder import MiniLMEmbedder


if __name__ == "__main__":
    encoder = MiniLMEmbedder()
    assert encoder.encode("test").shape == (384,)
    print("MiniLM is cached and ready.")

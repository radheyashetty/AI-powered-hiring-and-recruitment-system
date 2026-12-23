import unittest
import numpy as np
from src.embeddings.minilm_embedder import MiniLMEmbedder


class MiniLMEmbedderTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.embedder = MiniLMEmbedder()

    def test_embedding_dimensions(self):
        text = "Experienced Python developer with machine learning and SQL background."
        vector = self.embedder.encode(text)

        self.assertIsInstance(vector, np.ndarray)
        self.assertEqual(vector.shape, (384,))
        # Normalized vector norm should be approximately 1.0
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=4)

    def test_batch_encoding(self):
        texts = [
            "Data scientist skilled in Python and deep learning",
            "Frontend React and TypeScript engineer",
        ]
        vectors = self.embedder.encode(texts)
        self.assertEqual(vectors.shape, (2, 384))

    def test_semantic_similarity_relative_scoring(self):
        jd = "Seeking a machine learning engineer with experience in Python and deep neural networks."
        related_candidate = "Senior AI developer specializing in PyTorch, Python algorithms, and computer vision."
        unrelated_candidate = "Executive pastry chef with 10 years experience in French sourdough bakeries."

        score_related = self.embedder.match_candidate_to_job(related_candidate, jd)["semantic_score"]
        score_unrelated = self.embedder.match_candidate_to_job(unrelated_candidate, jd)["semantic_score"]

        self.assertGreater(score_related, score_unrelated)
        self.assertGreater(score_related, 50.0)
        self.assertLess(score_unrelated, 35.0)

    def test_demographic_anonymization_in_profile_text(self):
        candidate_with_demographics = {
            "name": "Alex Smith",
            "gender": "Female",
            "email": "alex.smith@example.com",
            "phone": "+1-555-0199",
            "address": "123 Elm Street",
            "skills": {"languages": ["Python", "SQL"], "software": ["Git", "Docker"]},
            "projects": [{"project_title": "Fraud Detection", "description": "Built XGBoost classifier."}],
            "internships": [{"role": "ML Intern", "details": "Processed tabular data."}],
        }

        profile_text = self.embedder.build_candidate_profile_text(candidate_with_demographics)

        # Protected attributes must NOT be in the text
        self.assertNotIn("Alex Smith", profile_text)
        self.assertNotIn("Female", profile_text)
        self.assertNotIn("alex.smith@example.com", profile_text)
        self.assertNotIn("555-0199", profile_text)
        self.assertNotIn("123 Elm Street", profile_text)

        # Technical competencies must be retained
        self.assertIn("Python", profile_text)
        self.assertIn("SQL", profile_text)
        self.assertIn("Fraud Detection", profile_text)
        self.assertIn("XGBoost", profile_text)

    def test_rank_candidates(self):
        jd = "Senior React and TypeScript frontend developer"
        cand_frontend = {
            "skills": {"languages": ["TypeScript", "JavaScript"], "software": ["React", "CSS"]},
            "projects": [{"project_title": "SPA Portal", "description": "Built modern UI in React."}],
        }
        cand_backend = {
            "skills": {"languages": ["C++", "Rust"], "software": ["Linux", "Embedded"]},
            "projects": [{"project_title": "Kernel Driver", "description": "Low level memory optimization."}],
        }

        ranked = self.embedder.rank_candidates([cand_backend, cand_frontend], jd)
        self.assertEqual(len(ranked), 2)
        # Frontend candidate should rank first
        self.assertEqual(ranked[0]["candidate"], cand_frontend)
        self.assertGreater(ranked[0]["semantic_score"], ranked[1]["semantic_score"])


if __name__ == "__main__":
    unittest.main()

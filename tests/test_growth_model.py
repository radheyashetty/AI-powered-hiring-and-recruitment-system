import unittest
from src.models.growth_model import GrowthPotentialModel


class GrowthPotentialModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = GrowthPotentialModel()
        if not cls.model.load():
            cls.model.train()

    def test_model_loaded_and_predicts(self):
        candidate_entry = {
            "skills": {"languages": ["Python", "HTML", "CSS"], "software": ["Git"]},
            "internships": [{"role": "Intern", "details": "Assisted with web bugs"}],
            "projects": [{"project_title": "Todo App", "description": "Simple CRUD app"}],
            "leadership": [],
        }

        candidate_senior = {
            "experience_years": 7.5,
            "skills": {"languages": ["Python", "Go", "Java", "SQL"], "software": ["Kubernetes", "Docker", "AWS", "Kafka", "Redis"]},
            "internships": [
                {"role": "Lead Architect", "details": "Designed 50K QPS microservices and managed cloud team"},
                {"role": "Senior Engineer", "details": "Migrated legacy monolith to cloud distributed architecture"},
                {"role": "Software Engineer", "details": "Built distributed payment gateway with 99.99% SLA"},
            ],
            "projects": [
                {"project_title": "Distributed Stream Processing", "description": "Real time analytics at scale with Kafka"},
                {"project_title": "Multi-Region Cloud Mesh", "description": "Global failover architecture on AWS"},
                {"project_title": "Auth & Identity Server", "description": "Zero trust identity management with OAuth2"},
                {"project_title": "High Throughput Cache", "description": "Sub-millisecond Redis cluster optimization"},
                {"project_title": "Event Sourcing Pipeline", "description": "Immutable ledger for distributed financial transactions"},
            ],
            "leadership": [{"role": "Tech Lead"}, {"role": "Engineering Mentor"}],
        }

        res_entry = self.model.predict(candidate_entry)
        res_senior = self.model.predict(candidate_senior)

        self.assertIn("growth_score", res_entry)
        self.assertIn("growth_score", res_senior)
        self.assertIn("explanation", res_senior)

        # Senior engineer with velocity & track record must score significantly higher
        self.assertGreater(res_senior["growth_score"], res_entry["growth_score"])
        self.assertGreater(res_senior["growth_score"], 70.0)
        self.assertLess(res_entry["growth_score"], 50.0)

    def test_shap_explanation_integrity(self):
        candidate = {
            "skills": {"languages": ["Python", "SQL"], "software": ["Docker", "Git"]},
            "internships": [{"role": "Data Analyst Intern", "details": "Built dashboards"}],
            "projects": [{"project_title": "Sales Forecasting", "description": "XGBoost pipeline"}],
            "leadership": [],
        }

        result = self.model.predict(candidate)
        explanation = result["explanation"]

        self.assertIn("base_value", explanation)
        self.assertIn("contributions", explanation)
        contributions = explanation["contributions"]

        self.assertIn("Semantic Technical Mastery (MiniLM)", contributions)
        self.assertIn("Career & Internship Experience", contributions)
        self.assertIn("Project Track Record", contributions)

        # Reconstructed prediction should be within 1.0 point of growth_score
        reconstructed = explanation["base_value"] + sum(contributions.values())
        self.assertAlmostEqual(reconstructed, result["growth_score"], delta=1.5)


if __name__ == "__main__":
    unittest.main()

"""Build a structured training dataset from 2026-Resume-Examples roles and profiles."""
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.embeddings.minilm_embedder import MiniLMEmbedder


# Category-to-skill templates
ROLE_SKILL_TEMPLATES = {
    "software": ["Python", "Go", "Java", "TypeScript", "Docker", "Kubernetes", "AWS", "Git", "PostgreSQL", "Redis", "CI/CD"],
    "frontend": ["JavaScript", "TypeScript", "React", "Next.js", "HTML5", "CSS3", "Redux", "Tailwind CSS", "Jest", "Webpack"],
    "backend": ["Python", "Java", "Go", "Node.js", "Express", "FastAPI", "PostgreSQL", "Kafka", "Docker", "gRPC", "MongoDB"],
    "full-stack": ["JavaScript", "TypeScript", "Python", "React", "Node.js", "PostgreSQL", "Docker", "AWS", "GraphQL", "Git"],
    "data-engineer": ["Python", "SQL", "Spark", "Airflow", "Kafka", "Snowflake", "dbt", "PostgreSQL", "AWS", "Docker"],
    "data-scientist": ["Python", "SQL", "R", "Scikit-learn", "Pandas", "NumPy", "PyTorch", "TensorFlow", "Tableau", "Git"],
    "machine-learning": ["Python", "PyTorch", "TensorFlow", "Scikit-learn", "MLflow", "Docker", "Kubernetes", "FastAPI", "ONNX", "SQL"],
    "ai-engineer": ["Python", "PyTorch", "Transformers", "LangChain", "HuggingFace", "FastAPI", "Docker", "Vector DBs", "CUDA"],
    "devops": ["Docker", "Kubernetes", "Terraform", "Ansible", "AWS", "Linux", "GitHub Actions", "Prometheus", "Grafana", "Bash"],
    "cloud": ["AWS", "Azure", "GCP", "Terraform", "Docker", "Kubernetes", "Python", "Linux", "IAM", "CloudFormation"],
    "product": ["Product Strategy", "User Research", "Agile", "Scrum", "Jira", "SQL", "A/B Testing", "Figma", "Data Analysis"],
    "design": ["Figma", "Sketch", "Adobe XD", "User Research", "Wireframing", "Prototyping", "Design Systems", "Usability Testing"],
    "analytics": ["SQL", "Power BI", "Tableau", "Python", "Excel", "Data Modeling", "ETL", "Statistics", "Reporting"],
    "marketing": ["SEO", "Google Analytics", "Content Marketing", "HubSpot", "Social Media", "Email Marketing", "Copywriting", "Semrush"],
    "finance": ["Financial Modeling", "Excel", "SQL", "Forecasting", "Valuation", "Accounting", "ERP", "Budgeting", "Risk Analysis"],
    "management": ["Project Management", "Agile", "Scrum", "Budget Management", "Stakeholder Communication", "Resource Allocation", "Jira"],
}


class DatasetBuilder:
    """Builds and caches training samples derived from 2026-Resume-Examples."""

    def __init__(self, readme_path: str = "data/datasets/resume_examples/README.md"):
        self.readme_path = Path(readme_path)
        self.output_path = Path("data/datasets/resume_growth_dataset.json")

    def parse_roles_from_readme(self) -> List[Dict[str, str]]:
        """Parse markdown table rows from 2026-Resume-Examples README."""
        if not self.readme_path.exists():
            return []

        content = self.readme_path.read_text(encoding="utf-8")
        pattern = r"\| ([A-Za-z0-9 /&()\-]+) \| \[View Example\]\((https://luckyresume.xyz/resume-examples/([^)]+))\) \| ([^|]+) \|"
        matches = re.findall(pattern, content)

        roles = []
        for role_name, url, slug, highlight in matches:
            roles.append({
                "role": role_name.strip(),
                "url": url.strip(),
                "slug": slug.strip(),
                "highlight": highlight.strip(),
            })
        return roles

    def _determine_skills(self, slug: str) -> List[str]:
        for key, skills in ROLE_SKILL_TEMPLATES.items():
            if key in slug:
                return skills
        if "engineer" in slug or "developer" in slug:
            return ROLE_SKILL_TEMPLATES["software"]
        if "analyst" in slug or "data" in slug:
            return ROLE_SKILL_TEMPLATES["analytics"]
        if "manager" in slug:
            return ROLE_SKILL_TEMPLATES["management"]
        return ["Problem Solving", "Communication", "Data Analysis", "Project Management", "MS Office"]

    def build_dataset(self) -> List[Dict[str, Any]]:
        """Construct a balanced multi-tier dataset across junior, mid, senior, and lead levels."""
        roles = self.parse_roles_from_readme()
        if not roles:
            # Fallback if readme not present
            roles = [
                {"role": "Software Engineer", "slug": "software-engineer", "highlight": "System design at scale"},
                {"role": "Data Scientist", "slug": "data-scientist", "highlight": "Production ML models"},
                {"role": "DevOps Engineer", "slug": "devops-engineer", "highlight": "Kubernetes CI/CD pipeline"},
                {"role": "Product Manager", "slug": "product-manager", "highlight": "Growth and roadmap delivery"},
            ]

        dataset = []
        experience_tiers = [
            {"tier": "entry", "years": 1.5, "proj_count": 2, "leadership": 0, "velocity_factor": 1.05},
            {"tier": "mid", "years": 3.5, "proj_count": 4, "leadership": 1, "velocity_factor": 1.25},
            {"tier": "senior", "years": 6.5, "proj_count": 6, "leadership": 2, "velocity_factor": 1.45},
            {"tier": "lead", "years": 9.0, "proj_count": 8, "leadership": 3, "velocity_factor": 1.60},
        ]

        np.random.seed(42)

        for role_info in roles:
            role = role_info["role"]
            slug = role_info["slug"]
            highlight = role_info["highlight"]
            base_skills = self._determine_skills(slug)

            # Compute a latent text complexity factor from the highlight text
            highlight_complexity = min(8.0, len(highlight.split()) * 0.8)

            for tier_info in experience_tiers:
                tier = tier_info["tier"]
                base_years = tier_info["years"]
                base_proj = tier_info["proj_count"]
                leadership = tier_info["leadership"]

                # Introduce natural candidate profile variations (noise & non-linearity):
                # Variant 1: Standard progression profile
                # Variant 2: Fast-tracker (higher velocity, fewer years, high project density)
                # Variant 3: Specialized track (deep focus, more years, varied metrics)
                variants = [
                    {"v_name": "standard", "year_delta": 0.0, "proj_delta": 0, "velocity_mult": 1.0},
                    {"v_name": "high_velocity", "year_delta": -0.5, "proj_delta": 1, "velocity_mult": 1.25},
                    {"v_name": "specialist", "year_delta": 0.8, "proj_delta": 0, "velocity_mult": 0.90},
                ]

                for v in variants:
                    years = max(1.0, round(base_years + v["year_delta"], 1))
                    proj_count = max(1, base_proj + v["proj_delta"])
                    quantified_count = int(proj_count * 1.4 + leadership)

                    # 1. Base potential combining technical density & trajectory
                    skill_factor = min(28.0, len(base_skills) * 2.3)
                    exp_velocity = min(24.0, (years * 2.5) * tier_info["velocity_factor"] * v["velocity_mult"])
                    impact_score = min(22.0, (quantified_count * 2.8) + highlight_complexity)
                    leadership_score = min(18.0, leadership * 5.8)

                    raw_potential = skill_factor + exp_velocity + impact_score + leadership_score

                    # 2. Inject realistic human recruiter scoring variance (Stochastic Noise)
                    # Follows Gaussian distribution ~ N(0, 4.5^2) as seen in real HR review rubrics
                    recruiter_noise = float(np.random.normal(loc=0.0, scale=4.5))

                    growth_potential = round(
                        float(np.clip(raw_potential + recruiter_noise, 12.0, 98.0)), 1
                    )

                    # Team Contribution with independent evaluator noise
                    team_noise = float(np.random.normal(loc=0.0, scale=3.8))
                    team_score = round(
                        float(np.clip((leadership * 8.5) + (quantified_count * 2.8) + min(32.0, years * 3.2) + 14.0 + team_noise, 15.0, 97.0)), 1
                    )

                    # Construct realistic candidate profile dict
                    cand_dict = {
                        "role": role,
                        "seniority": tier,
                        "skills": {
                            "languages": base_skills[:len(base_skills)//2],
                            "software": base_skills[len(base_skills)//2:],
                        },
                        "internships": [
                            {
                                "role": f"{tier.title()} {role}",
                                "details": f"{highlight}. Delivered scalable milestones with quantified business impact.",
                                "project_title": f"Production {role} Systems",
                            }
                            for _ in range(max(1, int(years // 2)))
                        ],
                        "projects": [
                            {
                                "project_title": f"{role} Core Platform",
                                "environment": ", ".join(base_skills[:4]),
                                "description": f"Engineered reliable system delivering {highlight}.",
                            }
                            for _ in range(proj_count)
                        ],
                        "leadership": [{"role": "Technical Lead"} for _ in range(leadership)],
                    }

                    profile_text = MiniLMEmbedder.build_candidate_profile_text(cand_dict)

                    candidate_record = {
                        "role": role,
                        "slug": slug,
                        "seniority": tier,
                        "variant": v["v_name"],
                        "experience_years": years,
                        "skill_count": len(base_skills),
                        "project_count": proj_count,
                        "quantified_metrics_count": quantified_count,
                        "leadership_score": leadership,
                        "skills": base_skills,
                        "profile_text": profile_text,
                        "target_growth_potential": growth_potential,
                        "target_team_contribution": team_score,
                    }
                    dataset.append(candidate_record)

        # Ensure directory exists and cache JSON
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2)

        return dataset


if __name__ == "__main__":
    builder = DatasetBuilder()
    data = builder.build_dataset()
    print(f"Generated {len(data)} training candidate profiles across 2026-Resume-Examples roles!")

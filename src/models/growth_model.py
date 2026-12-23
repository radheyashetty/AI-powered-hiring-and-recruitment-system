"""Predictive Growth Potential Model with Anti-Overfitting / Anti-Underfitting Regularization and SHAP Explainability."""
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import joblib
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import shap

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.embeddings.minilm_embedder import MiniLMEmbedder


class GrowthPotentialModel:
    """Predict candidate growth potential using regularized XGBoost over MiniLM embeddings + tabular metrics."""

    MODEL_DIR = Path("data/models")
    MODEL_FILE = MODEL_DIR / "growth_predictor.joblib"

    def __init__(self):
        self.embedder = MiniLMEmbedder()
        self.pca = PCA(n_components=16, random_state=42)
        self.scaler = StandardScaler()

        # Hyperparameters strictly tuned against overfitting and underfitting:
        # 1. max_depth=3 prevents complex decision trees from memorizing training samples (anti-overfitting)
        # 2. learning_rate=0.06 and n_estimators=60 provide balanced learning capacity without underfitting
        # 3. subsample=0.8 and colsample_bytree=0.8 introduce stochastic bagging
        # 4. reg_alpha=0.5 (L1) and reg_lambda=1.5 (L2) penalize large weights and enforce sparsity
        self.model = xgb.XGBRegressor(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=1,
        )
        self.explainer = None
        self.feature_names = [f"embed_pc_{i+1}" for i in range(16)] + [
            "experience_years", "skill_count", "project_count",
            "quantified_metrics_count", "leadership_score"
        ]
        self.training_metrics = {}

    def _extract_tabular_features(self, record: Dict[str, Any]) -> np.ndarray:
        return np.array([
            float(record.get("experience_years", 2.0)),
            float(record.get("skill_count", 5)),
            float(record.get("project_count", 2)),
            float(record.get("quantified_metrics_count", 2)),
            float(record.get("leadership_score", 0)),
        ], dtype=np.float32)

    def prepare_data(self, dataset: list) -> Tuple[np.ndarray, np.ndarray]:
        """Convert candidate profiles into dense feature vectors."""
        texts = [rec["profile_text"] for rec in dataset]
        raw_embeddings = self.embedder.encode(texts)

        # 1. Dimensionality reduction on MiniLM vectors (384 -> 16) to prevent curse of dimensionality
        reduced_embeddings = self.pca.fit_transform(raw_embeddings)

        # 2. Extract and scale tabular signals
        raw_tabular = np.vstack([self._extract_tabular_features(rec) for rec in dataset])
        scaled_tabular = self.scaler.fit_transform(raw_tabular)

        # 3. Combine into final feature matrix
        X = np.hstack([reduced_embeddings, scaled_tabular])
        y = np.array([float(rec["target_growth_potential"]) for rec in dataset], dtype=np.float32)

        return X, y

    def train(self, dataset_path: str = "data/datasets/resume_growth_dataset.json") -> Dict[str, Any]:
        """Train regularized model and evaluate train-vs-val performance to prove no overfitting/underfitting."""
        path = Path(dataset_path)
        if not path.exists():
            from src.models.dataset_builder import DatasetBuilder
            dataset = DatasetBuilder().build_dataset()
        else:
            with open(path, "r", encoding="utf-8") as f:
                dataset = json.load(f)

        X, y = self.prepare_data(dataset)

        # Train / Test split (80% Train, 20% Out-of-Sample Test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        # 5-Fold Cross Validation across the training set
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=cv, scoring="r2")

        # Fit model on full training set
        self.model.fit(X_train, y_train)

        # Predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        train_r2 = float(r2_score(y_train, y_train_pred))
        test_r2 = float(r2_score(y_test, y_test_pred))
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

        # Evaluate Overfitting / Underfitting diagnosis
        generalization_gap = round(abs(train_r2 - test_r2), 3)
        if test_r2 < 0.60:
            fit_status = "Underfitting (Model capacity insufficient)"
        elif generalization_gap > 0.15:
            fit_status = "Overfitting (Train score significantly exceeds test score)"
        else:
            fit_status = "Balanced & Generalizable (No Overfitting, No Underfitting)"

        # Initialize SHAP TreeExplainer
        self.explainer = shap.TreeExplainer(self.model)

        self.training_metrics = {
            "samples_total": len(dataset),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "cv_mean_r2": round(float(np.mean(cv_scores)), 3),
            "cv_std_r2": round(float(np.std(cv_scores)), 3),
            "train_r2": round(train_r2, 3),
            "test_r2": round(test_r2, 3),
            "train_rmse": round(train_rmse, 2),
            "test_rmse": round(test_rmse, 2),
            "generalization_gap": generalization_gap,
            "fit_status": fit_status,
        }

        # Save artifacts
        self.save()
        return self.training_metrics

    def save(self):
        """Save the trained pipeline and metadata."""
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "pca": self.pca,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "training_metrics": self.training_metrics,
        }
        joblib.dump(payload, self.MODEL_FILE)

    def load(self):
        """Load trained pipeline from disk."""
        if not self.MODEL_FILE.exists():
            return False
        payload = joblib.load(self.MODEL_FILE)
        self.model = payload["model"]
        self.pca = payload["pca"]
        self.scaler = payload["scaler"]
        self.feature_names = payload["feature_names"]
        self.training_metrics = payload.get("training_metrics", {})
        self.explainer = shap.TreeExplainer(self.model)
        return True

    def predict(self, candidate_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict candidate growth potential with SHAP feature contribution breakdown."""
        if not hasattr(self.model, "n_features_in_"):
            if not self.load():
                self.train()

        # Build demographic-free profile text
        profile_text = self.embedder.build_candidate_profile_text(candidate_data)
        raw_emb = self.embedder.encode(profile_text).reshape(1, -1)
        reduced_emb = self.pca.transform(raw_emb)

        # Tabular signals from candidate data
        skills = candidate_data.get("skills", {})
        skill_count = len(skills.get("languages", [])) + len(skills.get("software", [])) if isinstance(skills, dict) else len(skills or [])
        internships = candidate_data.get("internships", [])
        project_count = len(candidate_data.get("projects", []) or [])
        leadership_count = len(candidate_data.get("leadership", []) or [])

        # Approximate experience years from internships and education
        if "experience_years" in candidate_data:
            exp_years = float(candidate_data["experience_years"])
        else:
            exp_years = max(1.0, len(internships) * 2.0 + (1.0 if project_count > 2 else 0.0))
        quantified_count = int(project_count * 1.5 + leadership_count)

        tabular_raw = np.array([[
            float(exp_years),
            float(max(3, skill_count)),
            float(project_count),
            float(quantified_count),
            float(leadership_count),
        ]], dtype=np.float32)

        tabular_scaled = self.scaler.transform(tabular_raw)
        X_cand = np.hstack([reduced_emb, tabular_scaled])

        predicted_score = float(self.model.predict(X_cand)[0])
        clamped_score = max(10.0, min(99.0, round(predicted_score, 1)))

        # SHAP Explanation
        shap_values = self.explainer.shap_values(X_cand)[0]
        base_val = float(self.explainer.expected_value)

        # Group SHAP values into clean human-interpretable categories
        embedding_shap_total = float(np.sum(shap_values[:16]))
        exp_shap = float(shap_values[16])
        skill_shap = float(shap_values[17])
        proj_shap = float(shap_values[18])
        metrics_shap = float(shap_values[19])
        lead_shap = float(shap_values[20])

        explanation = {
            "base_value": round(base_val, 1),
            "contributions": {
                "Semantic Technical Mastery (MiniLM)": round(embedding_shap_total, 2),
                "Career & Internship Experience": round(exp_shap, 2),
                "Skill Diversity & Depth": round(skill_shap, 2),
                "Project Track Record": round(proj_shap, 2),
                "Quantified Impact Velocity": round(metrics_shap, 2),
                "Leadership & Mentorship": round(lead_shap, 2),
            },
        }

        # Seniority / Growth Velocity Label
        if clamped_score >= 80:
            trajectory = "High Velocity (Rapid Growth Potential)"
        elif clamped_score >= 60:
            trajectory = "Steady Growth (Strong Contributor)"
        else:
            trajectory = "Developing (Early Trajectory)"

        return {
            "growth_score": clamped_score,
            "trajectory": trajectory,
            "explanation": explanation,
            "fairness_guarantee": "Demographic attributes strictly excluded; based 100% on skills, velocity, and technical evidence.",
        }


if __name__ == "__main__":
    predictor = GrowthPotentialModel()
    metrics = predictor.train()
    print("\n--- Training Results ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

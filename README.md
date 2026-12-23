# FairHire AI | Talent Acquisition

FairHire AI parses PDF résumés and compares them with job descriptions using MiniLM. Students can see which skills match a role and which are missing before applying. Recruiters can post jobs, rank submissions and use blind review in the Streamlit dashboard.

## Run locally

Use a virtual environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose **Create account** to register as a student. To enable HR registration, set the **HR_ACCESS_CODE** environment variable to a private value before starting Streamlit. Without it, new HR registrations are disabled. Keep the value out of Git.

To parse a local PDF without launching the dashboard, run:

```sh
python main.py "path/to/sample.pdf"
```

## How the scores work

- PyMuPDF extracts text and links. The parser groups résumé sections and extracts fields such as skills and projects.
- The dashboard and demo use a single text encoder, `sentence-transformers/all-MiniLM-L6-v2`. It converts each structured résumé profile and job description into a 384-dimensional vector. Cosine similarity measures how closely their meanings match.
- The HR list sorts by 60% rule-based job fit and 40% MiniLM semantic similarity. Optional GitHub enrichment uses public profile and repository data. LinkedIn enrichment is disabled in the app.
- The experimental growth model uses XGBoost and 1,248 synthetic profiles generated from a [role index](data/datasets/resume_examples/README.md). The app trains it locally when no saved model is available. Its scores have not been validated against real employee outcomes.

First use may download model weights and take extra time for training. Only load model files you trust.

## Privacy and limitations

Use fictional examples for testing. The local SQLite database (`data/app.db`) stores uploaded PDFs and submission data. Blind review changes what reviewers see and does not remove identifying data from stored files. GitHub enrichment sends requests to GitHub. Keep databases, applicant files and debug reports private.

This is an educational prototype. Scores should not be used to make hiring decisions.

## Tests and demo

Run `python -m pytest tests` for the full suite. Model tests require model weights. To regenerate the synthetic dataset, run `python -m src.models.dataset_builder`.

Run `python -m scripts.download_models` to cache MiniLM before going offline. Try `python demo.py` to see how the [MiniLM demo](docs/legacy-demo.md) ranks fictional candidates.

The design proposals in `docs/` describe earlier research plans. This README describes the current implementation.

The original Talent Acquisition README credits **Muskaan S** as author.

# FairHire MiniLM demo

Run these commands from the repository root after installing the [project dependencies](../README.md).

```sh
python -m scripts.download_models
python test.py
python demo.py
```

The first command caches all-MiniLM-L6-v2. The CPU smoke test checks that two sample résumés produce a 2 × 384 matrix and prints their cosine similarity.

The demo ranks fictional candidates against a job description, compares pairs of résumés and measures how far each profile is from an example team's average embedding. This last calculation illustrates differences in résumé text. It does not measure actual team performance or contribute to the dashboard ranking.

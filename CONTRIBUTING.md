# Contributing to MaintenX AI

Thank you for your interest in **MaintenX AI**!

## Guidelines

1. **Zero Data Leakage:** Never split C-MAPSS data randomly by row—always use engine-grouped splits (`src/data/split.py`). Never tune hyperparameters or select champions on the official held-out test set.
2. **Causal Features Only:** Every engineered feature must depend strictly on current and historical cycles of the same `unit_nr`. Keep `test_causal_features_never_depend_on_future_cycles` passing.
3. **No Secrets or Raw Datasets:** Never commit `.env`, tokens, local `.db` files, or raw NASA `.txt` datasets. Use `python -m src.data.acquire`.
4. **Honest Reporting:** Report exact observed metrics (both capped and uncapped RUL) and clearly distinguish simulated/benchmark data from real industrial measurements.

## Local Checks Before Submitting a PR

```bash
# Python lint & tests
ruff check src backend tests scripts benchmarks --select E,F,W --ignore E501
python -m pytest tests/ -v

# Frontend type-check & production build
cd frontend && npm install && npm run build
```

# Autoresearch: Mainframe RAG Parameter Optimization

_The maintainer's agent-driven tuning runbook — usable as a template: point an agent at this file and eval/evaluate.py against your own corpus._

## Goal
Maximize `val_score` in `eval/evaluate.py` by tuning its search parameters.

## How to run
Stop the daemon (`mainframe down`) and copy the index's `index.lancedb` to a scratch
path, so that every run scores the same corpus:

```bash
cd /path/to/mainframe-mcp
python eval/evaluate.py --db /path/to/copy
```

Outputs JSON report to stdout and `val_score: X.XXXX` to stderr. **Higher is better.**

## What you can modify
ONLY the search parameters at the top of `eval/evaluate.py`:

```python
FETCH_MULTIPLIER = 2        # overfetch ratio for reranking (try: 2-8)
RERANK_TOP_K = 3            # results after reranking (try: 3-15)
CANDIDATE_POOL = None       # candidates fed to the reranker (try: 10-50; None reads the config)
```

The tier boosts are the `tiers` section of your `config.json`.

Do NOT modify CHUNK_SIZE or OVERLAP_RATIO — those require re-indexing.

## Rules
- Only modify the parameter values, not the evaluation logic
- Record every experiment: parameters and resulting val_score
- Try one parameter at a time first, then combinations
- The score is a composite: 40% MRR + 30% hit@1 + 30% text_match@1
- Test queries should cover a spread of project types across the indexed corpus

## What NOT to modify
- The test queries (`test_queries.json`)
- The scoring formula (`_metrics`)
- CHUNK_SIZE or OVERLAP_RATIO (require re-indexing)
- Any other file, except the `tiers` of your own `config.json`

## Baseline
Run with default parameters first to establish the baseline score on the same index copy.

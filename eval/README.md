# Evaluation set (hidden-facts cases)

This folder provides **example evaluation cases** to demonstrate:
- multi-hop consecutive search (3–4 hops)
- evidence/citation discipline
- contradiction handling and forced-iteration behavior
- registry/filings/sanctions coverage

## How to use
1. Replace the placeholder targets in `cases.json` with real public targets you choose.
2. Run:
```bash
python eval/run_eval.py --cases eval/cases.json --max-iters 6 --outdir outputs/eval_runs
```

## What “pass” means
A case passes if the run output contains:
- evidence from required authoritative domains (when specified)
- a structured report with citations (`[src_...]`)
- an auditable hop chain in `run_log.json` showing consecutive search refinement

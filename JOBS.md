# ft-gpt-oss Stage-1 eval — HF Jobs log

Track: `ft-gpt-oss`. Cap: **$3.50**. H200 = $5.00/hr = $0.0833/min.

| # | job id | flavor | what | started (UTC) | running_secs | cost |
|---|---|---|---|---|---|---|
| 2 | `6b128d96aacec4560615dd82` | cpu-basic | preflight attempt 1 — `bash -lc` eaten by the CLI's `-l/--label`, exit 127 | 2026-12-04T09:53Z | 7 s | $0.00 |
| 3 | `6b128deaaacec4560615dec4` | cpu-basic | preflight: image holds python3 3.12, vllm 0.32.0, numpy 2.2.6, hf_hub 2.2.0, both `/opt/gpt_oss_*` plugins | 2026-12-04T09:55Z | 42 s | $0.01 |
| 4 | `6b128eaa97152a0eced96f0a` | h200 | base 50 (done 10:14:45) + stage1 smoke 2 (10:19:41) + stage1 50 (10:38:00); bucket `evals/ft-gpt-oss-day4/run-20261204-01` + dataset `dario000000/ft-gpt-oss-evals` | 2026-12-04T09:58Z | 2413 s | $3.35 |

Job 4 was cancelled at 10:38:15 UTC, right after `stage1` published, which stopped it before the
optional stage1-under-training-template pass: base and stage1 came to 40.2 min, and that third
pass would have put the track at about $4.3 against a $3.50 cap.

**Spend: $3.36 of $3.50.** Nothing was pushed to a public remote; the eval dataset repo is private.

Both runs were served at `max_model_len` 32768 — the brief's number, now known to be wrong:
the checkpoint declares `max_position_embeddings: 131072`. Their `pass@1` (Base 3/50, Stage-1
8/50) is therefore window-bound and is not a score of record. The harness default is now the
checkpoint's own 131072; the re-run is a spend decision, costed in
`vibe-control/subvibes/ft-gpt-oss-eval/REPORT.md`.

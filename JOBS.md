# ft-gpt-oss Stage-1 eval — HF Jobs log

Track: `ft-gpt-oss`. Cap: **$3.50**. H200 = $5.00/hr = $0.0833/min.

| # | job id | flavor | what | started (UTC) | running_secs | cost |
|---|---|---|---|---|---|---|
| 2 | `6b128d96aacec4560615dd82` | cpu-basic | preflight attempt 1 — `bash -lc` eaten by the CLI's `-l/--label`, exit 127 | 2026-12-04T09:53Z | 7 s | $0.00 |
| 3 | `6b128deaaacec4560615dec4` | cpu-basic | preflight: image holds python3 3.12, vllm 0.32.0, numpy 2.2.6, hf_hub 2.2.0, both `/opt/gpt_oss_*` plugins | 2026-12-04T09:55Z | 42 s | $0.01 |
| 4 | `6b128eaa97152a0eced96f0a` | h200 | base 50 + stage1 smoke + stage1 50 + stage1-under-training-template 50, bucket `evals/ft-gpt-oss-day4/run-20261204-01` | 2026-12-04T10:00Z | running | — |

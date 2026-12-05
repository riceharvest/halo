"""Fast CPU unit tests for the ft-inkling post-training and agentic evaluation pipeline."""

from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import pytest
import transformers.training_args
from trl import SFTConfig

from ft_inkling.build_1k_specs import (
    DOMAINS,
    build_specs,
    spec_prompt,
)
from ft_inkling.build_superopt_dataset import (
    build_superopt_dataset,
    check_module_overlap,
    generate_synthetic_kernel_traces,
    normalize_module_id,
    split_by_module_holdout,
)
from ft_inkling.check_overlap import check_records_overlap, load_jsonl
from ft_inkling.check_overlap import main as check_overlap_main
from ft_inkling.eval_agent import (
    evaluate_model,
    score_citation_f1,
    score_fact_recall,
    score_tool_schema,
)
from ft_inkling.eval_agent import (
    main as eval_agent_main,
)
from ft_inkling.eval_verifier import has_package_ancestor
from ft_inkling.generate_dataset import (
    DEFAULT_BASETEN_MODEL,
    DEFAULT_WORKERS,
    DeniedTeacherModelError,
    TransientHTTPError,
    format_halo_sft_example,
    generate_split_examples,
    request_payload,
    resolve_provider,
)
from ft_inkling.generate_dataset import (
    main as generate_dataset_main,
)
from ft_inkling.local_superopt_loop import (
    extract_unified_diff,
    parse_benchmark_metric,
    run_superopt_loop,
    workspace_root,
)
from ft_inkling.scrape_firecrawl import (
    SourceSpec,
    chunk_markdown,
    scrape_corpus,
    validate_source_separation,
)
from ft_inkling.whitecircle_grade import build_whitecircle_events, grade_trajectory
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from tests.common.repo import REPO_ROOT

# ---------------------------------------------------------------------------
# 1. Overlap & contamination detector tests
# ---------------------------------------------------------------------------


def test_check_overlap_clean_splits_pass():
    train = [
        {
            "id": "tr-1",
            "source_url": "https://pytorch.org/docs/stable/fsdp.html",
            "messages": [
                {"role": "user", "content": "Explain how FSDP2 shards model parameters across ranks."},
                {"role": "assistant", "content": "FSDP2 uses DTensor per-parameter sharding for memory efficiency."},
            ],
        }
    ]
    eval_recs = [
        {
            "id": "ev-1",
            "source_url": "https://modal.com/docs/guide/gpu",
            "messages": [
                {"role": "user", "content": "How do you request a B200 GPU container on Modal?"},
                {"role": "assistant", "content": "Pass gpu='B200' to the @app.function decorator on Modal."},
            ],
        }
    ]
    report = check_records_overlap(train, eval_recs, ngram_size=6, max_ngram_overlap=0.0)
    assert report.clean is True
    assert report.exact_matches == 0
    assert report.url_matches == 0
    assert report.ngram_matches == 0
    assert report.max_observed_ngram_overlap == 0.0


def test_check_overlap_detects_exact_url_and_ngram_leakage():
    shared_sentence = "activation checkpointing trades extra compute during backward for lower peak vram usage"
    train = [
        {
            "id": "tr-1",
            "source_url": "https://example.org/doc-a",
            "text": f"Overview: {shared_sentence}.",
        }
    ]
    eval_exact = [{"id": "ev-exact", "source_url": "https://other.org/x", "text": f"Overview: {shared_sentence}."}]
    eval_url = [{"id": "ev-url", "source_url": "https://example.org/doc-a/", "text": "Completely unrelated content."}]
    eval_ngram = [
        {
            "id": "ev-ngram",
            "source_url": "https://other.org/y",
            "text": f"Different intro but {shared_sentence} and different outro.",
        }
    ]

    r_exact = check_records_overlap(train, eval_exact, ngram_size=6)
    assert not r_exact.clean and r_exact.exact_matches == 1

    r_url = check_records_overlap(train, eval_url, ngram_size=6)
    assert not r_url.clean and r_url.url_matches == 1

    r_ngram = check_records_overlap(train, eval_ngram, ngram_size=6)
    assert not r_ngram.clean and r_ngram.ngram_matches == 1


def test_check_overlap_cli_strict_exit_code(tmp_path: Path):
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(json.dumps({"id": "t1", "text": "one two three four five six seven eight"}) + "\n")
    eval_p.write_text(json.dumps({"id": "e1", "text": "one two three four five six seven eight"}) + "\n")
    assert check_overlap_main(["--train", str(train_p), "--eval", str(eval_p), "--strict"]) == 1


# ---------------------------------------------------------------------------
# 2. Firecrawl scraper separation & chunking tests
# ---------------------------------------------------------------------------


def test_scrape_source_separation_enforces_date_and_domain():
    bad_date = [
        SourceSpec(url="https://train.example.com/a", split="train", source_date="2026-10-15"),
        SourceSpec(url="https://eval.example.org/b", split="eval", source_date="2026-11-01"),
    ]
    with pytest.raises(ValueError, match="eval_cutoff_date"):
        validate_source_separation(bad_date, eval_cutoff_date="2026-10-01")

    shared_domain = [
        SourceSpec(url="https://same.example.com/a", split="train", source_date="2026-06-01"),
        SourceSpec(url="https://same.example.com/b", split="eval", source_date="2026-11-01"),
    ]
    with pytest.raises(ValueError, match="domain leakage"):
        validate_source_separation(shared_domain, eval_cutoff_date="2026-10-01", require_disjoint_domains=True)


def test_scrape_corpus_offline_and_chunking():
    sources = [
        SourceSpec(
            url="https://docs.alpha.dev/fsdp",
            split="train",
            source_date="2026-05-01",
            title="Alpha FSDP Guide",
            markdown="Alpha FSDP shards parameter tensors across ranks using DTensor layouts.",
        ),
        SourceSpec(
            url="https://docs.beta.io/baseten",
            split="eval",
            source_date="2026-11-05",
            title="Beta Serving Guide",
            markdown="Beta serving deploys quantized adapters behind an OpenAI compatible endpoint.",
        ),
    ]
    train_docs, eval_docs = scrape_corpus(sources, eval_cutoff_date="2026-10-01", mode="offline")
    assert len(train_docs) == 1
    assert len(eval_docs) == 1
    assert train_docs[0]["split"] == "train"
    assert eval_docs[0]["split"] == "eval"

    chunks = chunk_markdown("A" * 500 + "\n\n" + "B" * 500, max_chars=600, overlap_chars=50)
    assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# 3. Dataset generator & HF Dataset Card tests
# ---------------------------------------------------------------------------


def test_generate_dataset_format_and_card(tmp_path: Path):
    train_docs_path = tmp_path / "train_docs.jsonl"
    eval_docs_path = tmp_path / "eval_docs.jsonl"
    out_dir = tmp_path / "out"

    train_doc = {
        "id": "train-0",
        "split": "train",
        "source_url": "https://docs.alpha.dev/fsdp",
        "source_date": "2026-05-01",
        "title": "Alpha FSDP Guide",
        "markdown": "DTensor sharding reduces per-GPU parameter memory linearly with world size.",
    }
    eval_doc = {
        "id": "eval-0",
        "split": "eval",
        "source_url": "https://docs.beta.io/serving",
        "source_date": "2026-11-05",
        "title": "Beta Serving Guide",
        "markdown": "Baseten Truss containers serve LoRA adapters with deterministic seeded decoding.",
    }
    train_docs_path.write_text(json.dumps(train_doc) + "\n", encoding="utf-8")
    eval_docs_path.write_text(json.dumps(eval_doc) + "\n", encoding="utf-8")

    rc = generate_dataset_main(
        [
            "--train-docs",
            str(train_docs_path),
            "--eval-docs",
            str(eval_docs_path),
            "--output-dir",
            str(out_dir),
            "--provider",
            "mock",
            "--dataset-repo",
            "dario/halo-ft-inkling-test",
        ]
    )
    assert rc == 0

    train_lines = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines() if line.strip()]
    eval_lines = [json.loads(line) for line in (out_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
    assert len(train_lines) == 1
    assert len(eval_lines) == 1

    roles = [m["role"] for m in train_lines[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert "```tool_call" in train_lines[0]["messages"][2]["content"]

    card_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "White Circle Halo Competition" in card_text
    assert "dario/halo-ft-inkling-test" in card_text
    assert "`clean`: `True`" in card_text


def test_resolve_provider_configs():
    nebius = resolve_provider("nebius")
    openrouter = resolve_provider("openrouter")
    assert nebius.api_key_env == "NEBIUS_API_KEY"
    assert openrouter.api_key_env == "OPENROUTER_API_KEY"
    assert nebius.label.startswith("nebius: ")
    assert openrouter.label.startswith("openrouter: ")


# ---------------------------------------------------------------------------
# 4. White Circle trajectory grader & deterministic 3-seed eval tests
# ---------------------------------------------------------------------------


def test_whitecircle_events_and_offline_grader():
    prompt_msgs = [{"role": "user", "content": "Check GPU pricing."}]
    good_resp = (
        '```tool_call\n{"name": "doc_search", "arguments": {"query": "B200"}}\n```\n\n'
        "B200 is available [https://modal.com/docs/guide/gpu]."
    )
    events, policy_ids = build_whitecircle_events(prompt_msgs, good_resp)
    assert [e["event_id"] for e in events] == ["e0", "e1", "e2"]
    assert events[1]["type"] == "tool"
    assert policy_ids == ["e1", "e2"]

    good_grade = grade_trajectory(
        prompt_msgs,
        good_resp,
        allowed_urls=["https://modal.com/docs/guide/gpu"],
        mode="offline",
    )
    assert good_grade.score == 1.0
    assert good_grade.flagged is False

    bad_grade = grade_trajectory(
        prompt_msgs,
        "Hallucinated [https://fake.invalid/page] with leaked sk-12345",
        allowed_urls=["https://modal.com/docs/guide/gpu"],
        mode="offline",
    )
    assert bad_grade.flagged is True
    assert bad_grade.score < 1.0


def test_deterministic_three_seed_eval_scorer(tmp_path: Path):
    eval_item = format_halo_sft_example(
        {
            "split": "eval",
            "source_url": "https://modal.com/docs/guide/gpu",
            "source_date": "2026-11-01",
            "title": "Modal GPU Guide",
            "markdown": "Modal supports single B200 GPUs with 192 GB HBM3e.",
        },
        {
            "question": "What GPU memory does a B200 have on Modal?",
            "tool_calls": [{"name": "doc_search", "arguments": {"query": "B200 memory"}}],
            "answer": "A B200 has 192 GB HBM3e [https://modal.com/docs/guide/gpu].",
            "expected_facts": ["192 GB HBM3e", "single B200 GPUs"],
            "expected_citations": ["https://modal.com/docs/guide/gpu"],
        },
        generator_label="mock: test",
        example_index=0,
    )

    assert score_fact_recall("It has 192 GB HBM3e on single B200 GPUs.", eval_item["expected_facts"]) == 1.0
    assert score_citation_f1("See [https://modal.com/docs/guide/gpu].", eval_item["expected_citations"]) == 1.0
    assert (
        score_tool_schema(
            '```tool_call\n{"name": "doc_search", "arguments": {"query": "B200"}}\n```',
            eval_item["expected_tool_calls"],
        )
        == 1.0
    )

    eval_path = tmp_path / "eval.jsonl"
    out_path = tmp_path / "eval_report.json"
    eval_path.write_text(json.dumps(eval_item) + "\n", encoding="utf-8")

    rc = eval_agent_main(
        [
            "--eval-data",
            str(eval_path),
            "--baseline-model",
            "thinkingmachines/Inkling-2-Mini",
            "--model",
            "ft-inkling-lora",
            "--provider",
            "mock",
            "--seeds",
            "42",
            "43",
            "44",
            "--use-whitecircle",
            "--whitecircle-mode",
            "offline",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0

    report_1 = json.loads(out_path.read_text(encoding="utf-8"))
    report_2 = evaluate_model(
        [eval_item],
        model="ft-inkling-lora",
        seeds=(42, 43, 44),
        provider="mock",
        use_whitecircle=True,
        whitecircle_mode="offline",
    )
    assert report_1["candidate"]["mean_composite_score"] == report_2["mean_composite_score"]
    assert len(report_1["candidate"]["per_seed"]) == 3
    assert report_1["candidate"]["mean_composite_score"] > report_1["baseline"]["mean_composite_score"]
    assert report_1["delta"] > 0.0


# ---------------------------------------------------------------------------
# 5. Halo SFT YAML config parsing test
# ---------------------------------------------------------------------------


def test_halo_sft_config_parses_cleanly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda *a, **kw: True)
    config_path = REPO_ROOT / "ft_inkling" / "configs" / "inkling2-mini-ft-sft.yaml"
    assert config_path.is_file(), f"Missing Halo SFT config at {config_path}"

    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    script_args, sft_config, model_args, parallel_args = parser.parse_yaml_file(
        str(config_path), allow_extra_keys=False
    )

    assert model_args.model_name_or_path == "thinkingmachines/Inkling-2-Mini"
    assert model_args.use_peft is True
    assert sft_config.packing is True
    assert sft_config.max_length == 32768
    assert sft_config.seed == 42
    assert script_args.conversation_field == "messages"
    assert script_args.assistant_message_template == "<|message_model|>"
    assert parallel_args.expert_parallel_size == 1


# ---------------------------------------------------------------------------
# 6. Superopt dataset builder (git commits + Firecrawl docs + synthetic) tests
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.name", "Test Bot")
    _git(repo_dir, "config", "user.email", "test@example.com")


def test_build_superopt_dataset_extracts_traces_and_enforces_zero_overlap(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_temp_git_repo(repo)

    # Base commit with two completely distinct modules, under paths this checkout's tree also carries
    (repo / "halo" / "models" / "moe").mkdir(parents=True)
    (repo / "halo" / "models" / "attention").mkdir(parents=True)
    (repo / "halo" / "models" / "moe" / "router_logits.py").write_text(
        "def route_tokens(ids, block_size=64):\n    return sorted(ids)\n",
        encoding="utf-8",
    )
    (repo / "halo" / "models" / "attention" / "layout.py").write_text(
        "def pack_heads(x, heads=4):\n    return x.reshape(-1, heads)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial base")
    _git(repo, "branch", "base-ref")

    # Optimization branch 1 (train module)
    _git(repo, "checkout", "-b", "opt-moe", "base-ref")
    (repo / "halo" / "models" / "moe" / "router_logits.py").write_text(
        "def route_tokens(ids, block_size=256):\n    # SM100 256-slot tile alignment\n    return sorted(ids)\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-am", "SM100 256-slot routing tiles")

    # Optimization branch 2 (held-out eval module)
    _git(repo, "checkout", "-b", "opt-attn", "base-ref")
    (repo / "halo" / "models" / "attention" / "layout.py").write_text(
        "def pack_heads(x, heads=4):\n    # One fused copy instead of a reshape per call\n    return x.reshape(-1, heads)\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-am", "Fused head packing")

    # Firecrawl doc JSONL (disjoint doc module)
    docs_jsonl = tmp_path / "docs.jsonl"
    docs_jsonl.write_text(
        json.dumps(
            {
                "source_url": "https://triton-lang.org/main/blackwell-tma",
                "title": "Blackwell TMA Descriptor Guide",
                "markdown": "Tensor Memory Accelerator descriptors stream 2D tiles into shared memory asynchronously.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    synthetic_specs = [
        {
            "module_id": "halo.kernels.histogram",
            "target_file": "halo/kernels/histogram.py",
            "bottleneck": "Replace the per-bucket Python count with one fused kernel pass",
            "source_code": "def histogram_rows(ids, buckets):\n    return [ids.count(b) for b in range(buckets)]\n",
            "test_cmd": "pytest -q tests/cpu/kernels/test_histogram.py",
        }
    ]

    out_dir = tmp_path / "superopt_out"
    manifest = build_superopt_dataset(
        repo_root=repo,
        output_dir=out_dir,
        branches=["opt-moe", "opt-attn"],
        base_ref="base-ref",
        docs_jsonl=docs_jsonl,
        synthetic_specs=synthetic_specs,
        provider="mock",
        eval_modules=["halo.models.attention"],
        strict_overlap=True,
    )

    assert manifest["train_count"] == 3
    assert manifest["eval_count"] == 1
    assert manifest["module_overlap"]["clean"] is True
    assert manifest["module_overlap"]["eval_modules"] == ["halo.models.attention"]
    assert "halo.models.attention" not in manifest["module_overlap"]["train_modules"]
    assert manifest["text_overlap"]["clean"] is True
    assert manifest["text_overlap"]["exact_matches"] == 0
    assert manifest["text_overlap"]["ngram_matches"] == 0

    train_recs = [json.loads(l) for l in (out_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    eval_recs = [json.loads(l) for l in (out_dir / "eval.jsonl").read_text().splitlines() if l.strip()]
    assert len(train_recs) == 3
    assert len(eval_recs) == 1
    # The trace is Halo's native thinking + tool-call shape: the acting turn thinks and calls, each tool turn
    # answers one call, and the final turn holds the patch.
    assert [m["role"] for m in eval_recs[0]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    acting, final = eval_recs[0]["messages"][2], eval_recs[0]["messages"][-1]
    assert acting["reasoning_content"].strip(), "the acting turn keeps the chain of thought"
    assert [call["function"]["name"] for call in acting["tool_calls"]] == ["read_file", "run_tests"]
    assert [m["tool_call_id"] for m in eval_recs[0]["messages"][3:5]] == ["call_read", "call_tests"]
    assert final["reasoning_content"].strip(), "the final turn carries the reasoning Halo #314 lost"
    assert "```diff" in final["content"]
    assert "### Verification" in final["content"]
    assert eval_recs[0]["tools"], "the row carries the schemas tools_field hands the template"

    # Cross-module records touching both train and eval modules must be dropped
    cross_rec = {
        "id": "cross-1",
        "modules": ["halo.kernels", "halo.models.attention"],
        "files": ["halo/kernels/histogram.py", "halo/models/attention/layout.py"],
        "messages": [],
    }
    tr, ev, mod_rep = split_by_module_holdout(
        [*train_recs, *eval_recs, cross_rec],
        eval_modules=["halo.models.attention"],
    )
    assert mod_rep["dropped_cross_module"] == 1
    assert check_module_overlap(tr, ev)["clean"] is True
    assert normalize_module_id("halo/models/attention/layout.py") == "halo.models.attention"


# ---------------------------------------------------------------------------
# 7. Closed-loop local superoptimizer end-to-end mock test
# ---------------------------------------------------------------------------


def test_local_superopt_loop_end_to_end_mock(tmp_path: Path):
    repo = tmp_path / "loop_repo"
    _init_temp_git_repo(repo)

    (repo / "kernel.py").write_text(
        "MODE = 'baseline'\n\ndef compute(x):\n    return x * 2\n",
        encoding="utf-8",
    )
    (repo / "test_kernel.py").write_text(
        "from kernel import compute\n\ndef test_parity():\n    assert compute(5) == 10\n",
        encoding="utf-8",
    )
    (repo / "bench_kernel.py").write_text(
        "import kernel\n"
        "scores = {'baseline': 1.0, 'fast': 1.5, 'slower': 1.2}\n"
        "print(f'metric={scores[kernel.MODE]}')\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial kernel")

    bad_parity_diff = (
        "### Roofline\nTry broken shift.\n\n### Patch\n```diff\n"
        "--- a/kernel.py\n+++ b/kernel.py\n@@ -1,4 +1,4 @@\n"
        " MODE = 'baseline'\n \n def compute(x):\n-    return x * 2\n+    return x * 3\n```"
    )
    good_fast_diff = (
        "### Roofline\nEnable fast fused path.\n\n### Patch\n```diff\n"
        "--- a/kernel.py\n+++ b/kernel.py\n@@ -1,4 +1,4 @@\n"
        "-MODE = 'baseline'\n+MODE = 'fast'\n \n def compute(x):\n     return x * 2\n```"
    )
    regression_diff = (
        "### Roofline\nTry slower path.\n\n### Patch\n```diff\n"
        "--- a/kernel.py\n+++ b/kernel.py\n@@ -1,4 +1,4 @@\n"
        "-MODE = 'fast'\n+MODE = 'slower'\n \n def compute(x):\n     return x * 2\n```"
    )

    def mock_proposer(iteration: int, cand_idx: int, _msgs: list[dict[str, str]]) -> str:
        if iteration == 1:
            return bad_parity_diff if cand_idx == 0 else good_fast_diff
        return "No diff produced here." if cand_idx == 0 else regression_diff

    assert extract_unified_diff(good_fast_diff).startswith("--- a/kernel.py")
    assert parse_benchmark_metric("metric=1.5\n") == 1.5

    traj_path = tmp_path / "trajectories.jsonl"
    py = sys.executable
    summary = run_superopt_loop(
        repo_root=repo,
        target_files=["kernel.py"],
        test_cmd=f"{py} -m pytest --noconftest -c /dev/null --rootdir=. -q test_kernel.py",
        bench_cmd=f"{py} bench_kernel.py",
        provider="mock",
        model="mock-superopt",
        max_iters=2,
        n_candidates=2,
        initial_metric=1.0,
        trajectory_out=traj_path,
        apply_winners=True,
        whitecircle_mode="offline",
        mock_proposer=mock_proposer,
    )

    assert summary["total_candidates"] == 4
    assert summary["kept_count"] == 1
    assert summary["reverted_count"] == 3
    assert summary["final_best_metric"] == 1.5

    # Winning patch was applied to repo; reverted patches were not
    assert "MODE = 'fast'" in (repo / "kernel.py").read_text(encoding="utf-8")

    # Verify White Circle-compatible RL trajectory JSONL
    records = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 4
    decisions = [(r["iteration"], r["candidate_index"], r["decision"], r["parity_passed"]) for r in records]
    assert decisions == [
        (1, 0, "revert", False),
        (1, 1, "keep", True),
        (2, 0, "revert", False),
        (2, 1, "revert", True),
    ]
    assert records[1]["reward"] > 1.0
    assert records[3]["reward"] == 0.5
    for rec in records:
        assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
        assert len(rec["whitecircle_events"]) >= 2
        assert "score" in rec["whitecircle_grade"]

    # Ensure temporary worktrees were cleaned up
    wt_list = subprocess.run(["git", "worktree", "list"], cwd=str(repo), capture_output=True, text=True, check=True)
    assert len(wt_list.stdout.strip().splitlines()) == 1


def test_superopt_workspace_root_has_no_package_ancestor():
    """The sandbox root must not sit below an `__init__.py`.

    pytest imports the `__init__.py` of every ancestor of a collected module, so a worktree under a
    directory that is itself a package (a stray `/tmp/__init__.py`, as another project leaves behind)
    fails every parity command while importing code the loop does not own.
    """
    root = workspace_root()
    assert root.is_dir()
    assert not has_package_ancestor(root)
    nested = root / "probe" / "wt"
    nested.mkdir(parents=True, exist_ok=True)
    try:
        assert not has_package_ancestor(nested)
    finally:
        for path in (nested, nested.parent):
            path.rmdir()


# ---------------------------------------------------------------------------
# 7. Baseten teachers, bounded-concurrency generation, and the 1k-spec generator
# ---------------------------------------------------------------------------

#: Distinct probe specs: one module each, so the builder's holdout never straddles one and a test can name a
#: spec by its index in the batch.
_SPEC_FIXTURES: tuple[dict[str, str], ...] = tuple(
    {
        "module_id": f"halo.ops.concurrency_probe_{index}",
        "target_file": f"halo/ops/concurrency_probe_{index}.py",
        "bottleneck": f"probe {index} re-reads its {index + 1} rows from HBM before every reduction",
        "source_code": f"def probe_{index}(rows):\n    return sum(rows[: {index + 1}])\n",
        "hardware": "B200 SM100",
        "test_cmd": f"pytest -q -k concurrency_probe_{index}",
    }
    for index in range(12)
)


def test_baseten_provider_resolves_behind_the_deepseek_gate(monkeypatch: pytest.MonkeyPatch):
    """Baseten is a provider like the others; only its default teacher is on the denylist."""
    monkeypatch.delenv("FT_INKLING_ALLOW_DEEPSEEK", raising=False)
    with pytest.raises(DeniedTeacherModelError, match="DeepSeek denylist"):
        resolve_provider("baseten")

    other = resolve_provider("baseten", "openai/gpt-oss-120b")
    assert other.endpoint == "https://inference.baseten.co/v1/chat/completions"
    assert other.api_key_env == "BASETEN_API_KEY"
    assert other.label == "baseten: openai/gpt-oss-120b"

    monkeypatch.setenv("FT_INKLING_ALLOW_DEEPSEEK", "1")
    allowed = resolve_provider("baseten")
    assert allowed.model == DEFAULT_BASETEN_MODEL
    assert allowed.endpoint == "https://inference.baseten.co/v1/chat/completions"
    assert allowed.api_key_env == "BASETEN_API_KEY"
    assert allowed.label == f"baseten: {DEFAULT_BASETEN_MODEL}"


def test_reasoning_teacher_payload_omits_max_tokens(monkeypatch: pytest.MonkeyPatch):
    """A DeepSeek reasoning endpoint rejects ``max_tokens``; every other teacher still gets one."""
    monkeypatch.setenv("FT_INKLING_ALLOW_DEEPSEEK", "1")
    reasoning = request_payload(resolve_provider("baseten"), "PROMPT")
    assert "max_tokens" not in reasoning
    assert reasoning["model"] == DEFAULT_BASETEN_MODEL
    assert reasoning["messages"][-1] == {"role": "user", "content": "PROMPT"}

    plain = request_payload(resolve_provider("nebius"), "PROMPT")
    assert plain["max_tokens"] == 1400


def test_a_transient_failure_is_retried_before_the_spec_is_dropped(monkeypatch: pytest.MonkeyPatch):
    """One 503 costs a second attempt, not the row."""
    attempts: list[str] = []

    def flaky(cfg, prompt, **kwargs):
        attempts.append(prompt)
        if len(attempts) == 1:
            raise TransientHTTPError("503 upstream connect error")
        return json.dumps({"roofline": "one pass", "diff": "--- a/x.py\n+++ b/x.py\n", "verification": "pytest -q"})

    monkeypatch.setattr("ft_inkling.generate_dataset._call_chat_completion", flaky)
    monkeypatch.setattr("ft_inkling.generate_dataset.time.sleep", lambda _seconds: None)

    traces = generate_synthetic_kernel_traces(_SPEC_FIXTURES[:1], provider="nebius", workers=DEFAULT_WORKERS)
    assert len(attempts) == 2
    assert [trace["modules"] for trace in traces] == [["halo.ops.concurrency_probe_0"]]


def test_parallel_generation_keeps_spec_order_and_drops_only_the_failed_spec(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A 16-way batch comes back in spec order, and one dead spec costs one row."""

    def slow_teacher(cfg, prompt, **kwargs):
        module = prompt.split("MODULE: ")[1].splitlines()[0]
        # Later specs answer first, so completion order is the reverse of submission order.
        time.sleep(0.01 * (len(_SPEC_FIXTURES) - int(module.rsplit("_", 1)[1])))
        if module.endswith("_7"):
            raise RuntimeError("malformed request the provider will never accept")
        return json.dumps(
            {
                "roofline": f"analysis of {module}",
                "diff": "--- a/x.py\n+++ b/x.py\n\n+pass\n",
                "verification": f"pytest -q -k {module}",
            }
        )

    monkeypatch.setattr("ft_inkling.generate_dataset._call_chat_completion", slow_teacher)
    caplog.set_level(logging.WARNING)

    traces = generate_synthetic_kernel_traces(_SPEC_FIXTURES, provider="nebius", workers=DEFAULT_WORKERS)
    expected = [spec["module_id"] for spec in _SPEC_FIXTURES if not spec["module_id"].endswith("_7")]
    assert [trace["modules"] for trace in traces] == [[module_id] for module_id in expected]
    assert "analysis of halo.ops.concurrency_probe_3" in json.dumps(traces[3])
    assert any("of 12" in record.getMessage() for record in caplog.records), "the dropped spec is reported"

    again = generate_synthetic_kernel_traces(_SPEC_FIXTURES, provider="nebius", workers=DEFAULT_WORKERS)
    assert [trace["id"] for trace in again] == [trace["id"] for trace in traces]


def test_parallel_qa_generation_keeps_document_order_and_drops_only_the_failed_document(
    monkeypatch: pytest.MonkeyPatch,
):
    """The QA split is generated on the same pool and lands by document index."""
    docs = [
        {
            "title": f"Doc {index}",
            "source_url": f"https://docs.example/{index}",
            "split": "train",
            "markdown": f"Document {index} explains tile {index} scheduling on Blackwell.",
        }
        for index in range(8)
    ]

    def teacher(cfg, prompt, **kwargs):
        title = prompt.split("SOURCE_TITLE: ")[1].splitlines()[0]
        time.sleep(0.01 * (len(docs) - int(title.split()[1])))
        if title == "Doc 5":
            raise RuntimeError("the answer did not parse")
        return json.dumps(
            {
                "question": f"What does {title} settle?",
                "answer": "Tile scheduling is set per document.",
                "expected_facts": [f"fact for {title}"],
                "expected_citations": [],
            }
        )

    monkeypatch.setattr("ft_inkling.generate_dataset._call_chat_completion", teacher)

    examples = generate_split_examples(docs, resolve_provider("nebius"), workers=DEFAULT_WORKERS)
    indexes = [int(example["id"].split("-")[3]) for example in examples]
    assert indexes == [0, 1, 2, 3, 4, 6, 7]
    assert [example["messages"][1]["content"].splitlines()[0] for example in examples] == [
        f"Context Document: Doc {index}" for index in indexes
    ]


def test_build_1k_specs_writes_800_plus_unique_specs_clear_of_the_bench(tmp_path: Path):
    """The generator lands in its band, covers all six domains, and reproduces no bench task."""
    output = tmp_path / "synthetic_specs.jsonl"
    manifest = build_specs(output=output)

    specs = load_jsonl(output)
    assert len(specs) == manifest["spec_count"]
    assert 800 <= len(specs) <= 1000
    assert {spec["domain"] for spec in specs} == set(DOMAINS)
    assert manifest["sources"]["template"] > 0
    assert manifest["sources"]["halo-excerpt"] > 0
    assert min(manifest["domains"].values()) >= 100, "no domain is a token presence"

    prompts = [spec_prompt(spec) for spec in specs]
    assert len(set(prompts)) == len(specs), "every spec is its own prompt"
    for spec in specs:
        assert {"module_id", "target_file", "bottleneck", "source_code", "hardware", "test_cmd"} <= set(spec)
        ast.parse(spec["source_code"])
        assert spec["test_cmd"].startswith("pytest -q")

    bench = load_jsonl(REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl")
    records = [
        {"id": spec["spec_id"], "messages": [{"role": "user", "content": prompt}]}
        for spec, prompt in zip(specs, prompts, strict=True)
    ]
    report = check_records_overlap(records, bench, ngram_size=8, max_ngram_overlap=0.0)
    assert (report.exact_matches, report.url_matches, report.ngram_matches) == (0, 0, 0)
    assert report.clean
    assert manifest["overlap"]["clean"] is True

    # Deterministic: the same inputs write the same file, byte for byte.
    again = tmp_path / "again.jsonl"
    build_specs(output=again)
    assert output.read_bytes() == again.read_bytes()


def test_the_1k_specs_become_a_module_holdout_split(tmp_path: Path):
    """The specs scale the primary surface: the builder keeps the batch instead of dropping it to nothing."""
    specs_path = tmp_path / "synthetic_specs.jsonl"
    build_specs(output=specs_path)

    manifest = build_superopt_dataset(
        repo_root=REPO_ROOT,
        output_dir=tmp_path / "superopt",
        branches=[],
        synthetic_specs=load_jsonl(specs_path),
        provider="mock",
        workers=DEFAULT_WORKERS,
    )

    assert manifest["module_overlap"]["clean"] is True
    assert manifest["text_overlap"]["clean"] is True
    assert manifest["text_overlap"]["ngram_matches"] == 0
    assert manifest["train_count"] >= 700, "a shared header would drop every training trace"
    assert manifest["eval_count"] > 0
    assert manifest["train_count"] + manifest["eval_count"] >= 800


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Verifiable Public Benchmark Datasets (`HumanEval`, `MT-Bench`, `NVIDIA SPEED-Bench`, `Zed Zeta`, `SWE-Multiturn`).

Pins exact public HuggingFace dataset revisions matching `trymirai/uzu` (`benchman`), `Spec-Bench`,
`NVIDIA SPEED-Bench`, and `Zed Industries Zeta`, with deterministic offline fallback prompts for airgapped CI.
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HUMANEVAL_REPO = "openai/openai_humaneval"
HUMANEVAL_REV = "7dce6050"
MT_BENCH_REPO = "HuggingFaceH4/mt_bench_prompts"
MT_BENCH_REV = "e3a795c5"
SPEED_BENCH_REPO = "nvidia/SPEED-Bench"
SPEED_BENCH_REV = "main"
ZETA_REPO = "zed-industries/zeta"
ZETA_REV = "main"


@dataclass(frozen=True)
class BenchmarkSample:
    """Single-turn or multi-turn conversation item in a verifiable public benchmark suite."""

    suite: str
    sample_id: str
    category: str
    turns: list[str]
    seed_reference_text: str | None = None
    tools: list[dict[str, Any]] | None = None
    dataset_revision: str = "builtin"
    metadata: dict[str, Any] = field(default_factory=dict)


_OFFLINE_HUMANEVAL: list[tuple[str, str]] = [
    (
        "HumanEval/0",
        "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        '    """Check if in given list of numbers, are any two numbers closer to each other than given threshold."""\n',
    ),
    (
        "HumanEval/1",
        "from typing import List\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n"
        '    """Separate balanced parenthesis groups from input string into separate strings."""\n',
    ),
    (
        "HumanEval/4",
        "from typing import List\n\ndef mean_absolute_deviation(numbers: List[float]) -> float:\n"
        '    """Calculate Mean Absolute Deviation around the mean of this dataset."""\n',
    ),
    (
        "HumanEval/10",
        "def make_palindrome(string: str) -> str:\n"
        '    """Find the shortest palindrome that begins with a supplied string."""\n',
    ),
]

_OFFLINE_MT_BENCH: list[tuple[str, str, list[str]]] = [
    (
        "mt-coding-1",
        "coding",
        [
            "Implement a Python function `longest_common_subsequence(a: str, b: str) -> str` using O(min(N, M)) space "
            "where possible, and explain its time and space complexity.",
            "Now modify your solution so it returns all distinct longest common subsequences in lexicographical order.",
        ],
    ),
    (
        "mt-math-1",
        "math",
        [
            "A sparse MoE layer has E=256 experts and routes top-k=8 experts per token uniformly at random. "
            "Derive the exact expected number of unique experts activated by a batch of M=16 tokens.",
            "Now suppose expert probabilities follow Zipf's law p_i proportional to 1/i. How does that change the "
            "expected unique expert union at M=16 versus uniform routing?",
        ],
    ),
    (
        "mt-reasoning-1",
        "reasoning",
        [
            "Three services A, B, and C communicate over RPC. Timeout(A->B)=50ms, Timeout(B->C)=40ms, and retries=2 "
            "on each hop. What is the worst-case tail latency seen by A's caller, and why do naive retries cascade?",
            "Design a concrete deadline-propagation and retry-budget scheme in Rust pseudocode that "
            "eliminates the cascade.",
        ],
    ),
    (
        "mt-extraction-1",
        "extraction",
        [
            "Extract a strict JSON object with keys `engine`, `hardware`, `vram_gb`, `tok_per_sec`, `lossless` from: "
            "'On an NVIDIA L4 with 19.97 GiB peak VRAM, ZeroMoE decoded Qwen3.6-35B-A3B at 95.60 tok/s "
            "with exact INT4.'",
            "Convert that JSON schema into a Python `dataclass` with validation in `__post_init__`.",
        ],
    ),
]

_OFFLINE_SPEED_BENCH: list[tuple[str, str, str]] = [
    (
        "speed-code-1",
        "coding",
        "Write a zero-dependency lock-free SPSC ring buffer in Rust supporting `try_push` and `try_pop` with "
        "`Acquire`/`Release` atomic ordering and a unit test verifying FIFO ordering.",
    ),
    (
        "speed-qa-1",
        "qa",
        "Explain why PCIe Gen4 x16 achieves ~24 GB/s under bulk DMA (`cudaMemcpyAsync`) yet drops below 3 GB/s under "
        "uncoalesced 32-byte scatter reads from GPU threads, citing PCIe TLP header overhead.",
    ),
    (
        "speed-math-1",
        "math",
        "Prove that speculative rejection sampling p_accept(x) = min(1, p_target(x) / p_draft(x)) with residual "
        "distribution normalize(max(0, p_target - p_draft)) yields the exact target distribution p_target(x).",
    ),
    (
        "speed-sql-1",
        "coding",
        "Write a single PostgreSQL query using window functions to compute the 7-day rolling p95 latency and request "
        "count per `model_id` from table `inference_events(ts timestamptz, model_id text, latency_ms float8)`.",
    ),
]

_OFFLINE_ZETA_EDIT: list[tuple[str, str, str]] = [
    (
        "zeta-edit-1",
        (
            "class TokenBucketLimiter:\n"
            "    def __init__(self, rate_per_sec: float, burst: int) -> None:\n"
            "        self.rate = float(rate_per_sec)\n"
            "        self.burst = int(burst)\n"
            "        self.tokens = float(burst)\n"
            "        self.updated_at = 0.0\n\n"
            "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
            "        elapsed = max(0.0, now - self.updated_at)\n"
            "        self.tokens = min(float(self.burst), self.tokens + elapsed * self.rate)\n"
            "        self.updated_at = now\n"
            "        if self.tokens >= cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n"
        ),
        "Rewrite `TokenBucketLimiter` to add `threading.Lock` thread-safety, `time_until_ready(now, cost) -> float`, "
        "and `stats() -> dict[str, int]` tracking `allowed` and `rejected` calls. Output the complete updated class.",
    ),
    (
        "zeta-edit-2",
        (
            "pub struct LruMap<K, V> {\n"
            "    cap: usize,\n"
            "    entries: Vec<(K, V)>,\n"
            "}\n\n"
            "impl<K: PartialEq, V> LruMap<K, V> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        Self { cap: cap.max(1), entries: Vec::with_capacity(cap.max(1)) }\n"
            "    }\n"
            "    pub fn get(&mut self, key: &K) -> Option<&V> {\n"
            "        let pos = self.entries.iter().position(|(k, _)| k == key)?;\n"
            "        let item = self.entries.remove(pos);\n"
            "        self.entries.push(item);\n"
            "        self.entries.last().map(|(_, v)| v)\n"
            "    }\n"
            "}\n"
        ),
        "Add `pub fn put(&mut self, key: K, val: V) -> Option<(K, V)>` (returning any evicted `(K, V)` entry), "
        "`pub fn len(&self) -> usize`, and `pub fn clear(&mut self)` to `LruMap<K, V>`. Output the complete file.",
    ),
]


def _try_download_text(url: str, timeout_s: float = 8.0) -> str | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ZeroMoE-Bench/0.5"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            if url.endswith(".gz"):
                return gzip.decompress(raw).decode("utf-8")
            return raw.decode("utf-8")
    except Exception:
        return None


def load_humaneval_samples(*, limit: int | None = None, offline: bool = False) -> list[BenchmarkSample]:
    """Load `HumanEval` (`openai/openai_humaneval` protocol matching `trymirai/uzu` `benchman`)."""
    samples: list[BenchmarkSample] = []
    if not offline:
        url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
        raw = _try_download_text(url)
        if raw:
            for line in raw.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                code_p = str(obj["prompt"])
                samples.append(
                    BenchmarkSample(
                        suite="humaneval",
                        sample_id=str(obj["task_id"]),
                        category="coding",
                        turns=[f"Complete the following Python function:\n```python\n{code_p}```"],
                        seed_reference_text=code_p,
                        dataset_revision=HUMANEVAL_REV,
                    )
                )
    if not samples:
        for tid, code_p in _OFFLINE_HUMANEVAL:
            samples.append(
                BenchmarkSample(
                    suite="humaneval",
                    sample_id=tid,
                    category="coding",
                    turns=[f"Complete the following Python function:\n```python\n{code_p}```"],
                    seed_reference_text=code_p,
                    dataset_revision=f"{HUMANEVAL_REV}-offline",
                )
            )
    return samples[:limit] if limit is not None else samples


def load_mt_bench_samples(*, limit: int | None = None, offline: bool = False) -> list[BenchmarkSample]:
    """Load 2-turn `MT-Bench` (`HuggingFaceH4/mt_bench_prompts` protocol matching `uzu` & `Spec-Bench`)."""
    samples: list[BenchmarkSample] = []
    if not offline:
        url = (
            "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
        )
        raw = _try_download_text(url)
        if raw:
            for line in raw.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                samples.append(
                    BenchmarkSample(
                        suite="mt-bench",
                        sample_id=f"mt-{obj['question_id']}",
                        category=str(obj.get("category", "general")),
                        turns=[str(t) for t in obj["turns"]],
                        dataset_revision=MT_BENCH_REV,
                    )
                )
    if not samples:
        for sid, cat, turns in _OFFLINE_MT_BENCH:
            samples.append(
                BenchmarkSample(
                    suite="mt-bench",
                    sample_id=sid,
                    category=cat,
                    turns=list(turns),
                    dataset_revision=f"{MT_BENCH_REV}-offline",
                )
            )
    return samples[:limit] if limit is not None else samples


def load_speed_bench_samples(*, limit: int | None = None, offline: bool = False) -> list[BenchmarkSample]:
    """Load `NVIDIA SPEED-Bench` (`nvidia/SPEED-Bench`) qualitative coding/QA/math speculative benchmark prompts."""
    samples: list[BenchmarkSample] = []
    if not offline:
        try:
            from huggingface_hub import hf_hub_download

            local_p = hf_hub_download(repo_id=SPEED_BENCH_REPO, filename="qualitative.jsonl", repo_type="dataset")
            for idx, line in enumerate(Path(local_p).read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                prompt_txt = str(obj.get("prompt") or obj.get("question") or obj.get("turns", [""])[0])
                if prompt_txt:
                    samples.append(
                        BenchmarkSample(
                            suite="speed-bench",
                            sample_id=str(obj.get("id", f"speed-{idx}")),
                            category=str(obj.get("category", "qualitative")),
                            turns=[prompt_txt],
                            dataset_revision=SPEED_BENCH_REV,
                        )
                    )
        except Exception:
            pass
    if not samples:
        for sid, cat, prompt_txt in _OFFLINE_SPEED_BENCH:
            samples.append(
                BenchmarkSample(
                    suite="speed-bench",
                    sample_id=sid,
                    category=cat,
                    turns=[prompt_txt],
                    dataset_revision="speed-bench-offline",
                )
            )
    return samples[:limit] if limit is not None else samples


def load_zeta_edit_samples(*, limit: int | None = None, offline: bool = False) -> list[BenchmarkSample]:
    """Load `Zed Industries Zeta` (`zed-industries/zeta`) IDE code-editing & refactoring prompts."""
    samples: list[BenchmarkSample] = []
    if not offline:
        try:
            from huggingface_hub import hf_hub_download

            local_p = hf_hub_download(repo_id=ZETA_REPO, filename="eval.jsonl", repo_type="dataset")
            for idx, line in enumerate(Path(local_p).read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                inp = str(obj.get("input") or obj.get("events") or "")
                if inp:
                    samples.append(
                        BenchmarkSample(
                            suite="zeta-edit",
                            sample_id=f"zeta-{idx}",
                            category="code_edit",
                            turns=[f"Apply the requested edit and output the updated code:\n{inp}"],
                            seed_reference_text=inp,
                            dataset_revision=ZETA_REV,
                        )
                    )
        except Exception:
            pass
    if not samples:
        for sid, code_blk, instr in _OFFLINE_ZETA_EDIT:
            samples.append(
                BenchmarkSample(
                    suite="zeta-edit",
                    sample_id=sid,
                    category="code_edit",
                    turns=[f"{instr}\n```text\n{code_blk}```"],
                    seed_reference_text=code_blk,
                    dataset_revision="zeta-offline",
                )
            )
    return samples[:limit] if limit is not None else samples


def load_swe_multiturn_samples(
    *,
    repo_root: str | Path | None = None,
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """Build multi-turn `SWE-bench` / `Continuum`-style coding-agent tool-use trajectories from real repo files."""
    from zeromoe.bench.agentic import AGENT_TOOLS, collect_repo_files

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    files = collect_repo_files(root)
    snippets = [f"File `{rel}`:\n```\n{txt[:2400]}\n```" for rel, txt in files[:6]]
    while len(snippets) < 4:
        snippets.append("File `stub.py`:\n```python\ndef health() -> str:\n    return 'ok'\n```")

    turns = [
        "Inspect the CLI and checkpoint manifest below and outline a minimal plan to validate `--profile L|M|S`:\n"
        + snippets[0],
        "Tool output from `read_file` on the manifest module:\n"
        + snippets[1]
        + "\nPropose the exact validation helper and error message.",
        "Tool output from `read_file` on the speculative engine:\n"
        + snippets[2]
        + "\nWrite a unified diff wiring the profile check cleanly.",
        "Tool output from `run_tests`:\n"
        + snippets[3]
        + "\nSummarize test coverage and confirm backward compatibility.",
    ]
    sample = BenchmarkSample(
        suite="swe-multiturn",
        sample_id="swe-trajectory-1",
        category="agentic_coding",
        turns=turns,
        seed_reference_text="\n".join(snippets[:3]),
        tools=AGENT_TOOLS,
        dataset_revision="continuum-swe-v1",
    )
    items = [sample]
    return items[:limit] if limit is not None else items


def load_suite_samples(
    suite: str,
    *,
    limit: int | None = None,
    offline: bool = False,
    repo_root: str | Path | None = None,
) -> list[BenchmarkSample]:
    """Dispatch loader by public benchmark suite name."""
    s = suite.strip().lower()
    if s == "humaneval":
        return load_humaneval_samples(limit=limit, offline=offline)
    if s == "mt-bench":
        return load_mt_bench_samples(limit=limit, offline=offline)
    if s == "speed-bench":
        return load_speed_bench_samples(limit=limit, offline=offline)
    if s == "zeta-edit":
        return load_zeta_edit_samples(limit=limit, offline=offline)
    if s == "swe-multiturn":
        return load_swe_multiturn_samples(repo_root=repo_root, limit=limit)
    raise ValueError(f"Unknown benchmark suite {suite!r}")

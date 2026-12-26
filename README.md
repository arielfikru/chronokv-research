# ChronoKV

![ChronoKV: O(1) Mid-Context Page Updates vs Prefix-Cache Suffix Recomputation](assets/chronokv_banner.png)

**Position-independent Pre-RoPE `4K2V` KV caching + single-pass query-fused cross-page bridging (`Bridge-KV`) for frozen LLMs — enabling $O(1)$ mid-context updates and order-agnostic RAG KV reuse.**

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Architecture](https://img.shields.io/badge/Docs-ARCHITECTURE.md-2563eb.svg)](ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Companion Server:** Looking for an OpenAI-compatible server with live document editing, SQLite metadata locking, and a playground UI? See **[ChronoKV Server](https://github.com/arielfikru/chronokv-server)** (sibling repo `chronokv-server`).

---

## Install

```bash
# 1-command install (research library)
pip install git+https://github.com/arielfikru/chronokv-research.git

# Editable dev install (clone + CPU tests)
git clone https://github.com/arielfikru/chronokv-research.git
cd chronokv-research
pip install -e ".[dev]"          # add "gpu" for Triton kernels: pip install -e ".[gpu,dev]"
pytest -q -m "not gpu" tests/
```

---

## Why ChronoKV?

Standard prefix caching (vLLM, SGLang) breaks whenever a document in the middle of a multi-document prompt changes or reorders, forcing $O(k - j)$ suffix recomputation. Full prefill avoids staleness but scales linearly with context length.

ChronoKV stores each 256-token page independently in **Pre-RoPE `4K2V`** format (per-channel INT4 keys, per-token INT2 values; **4.49× smaller than BF16** in pinned host RAM: `6.24–8.02 MiB/page` vs `28.0–36.0 MiB/page`), unpacks and applies target-position RoPE on the fly, and selectively recomputes a small subset of cross-page bridge tokens (5%–15%) **fused with query prefill in a single forward pass** — reading frozen LLM weights from HBM once.

- **$O(1)$ Mid-Context Updates:** `6.29×–9.46×` faster mean update latency vs. `FlexAttention` rectangular-causal suffix recomputation at $k=32$ (up to `18.7×` at index 0; `0.85×–0.88×` at tail index 31), with `0.00` stale-value hallucination by construction (in-place page replacement).
- **4.49× Host-RAM Compression:** Fits `510–656` 8K-token documents in 128 GiB pinned host RAM vs. `113–146` in BF16 (analytic capacity).
- **Training-Free:** Works on frozen HuggingFace CausalLMs (`Qwen3-1.7B`, `Qwen3-8B`, `Llama-3.2-3B`, `Llama-3.1-8B`).

---

## Benchmarks (NVIDIA L4, Frozen Backbones)

All numbers below are verified directly against raw JSON logs in [`evals/`](evals/) (`python3 scripts/summarize_evals.py`) and detailed in [`paper/main.pdf`](paper/main.pdf).

### 1. Cold-Pool TTFT Scaling ($k=4 \to 32$, 1K–8K Tokens)

![Cold-Pool E2E TTFT Scaling across Qwen3-1.7B, Llama-3.1-8B, and Qwen3-8B on NVIDIA L4](assets/ttft_scaling.png)

**8K Cold-Pool TTFT Scaling ($k=32$ pages, `p50` ms):**

| Model | `Br-5%` (NP / Pipe) | `CB-4K2V-5%` (iso-mem) | `CB-BF16-Pipe-5%` | `Raw-Text` (HF eager) | `Br5` vs `CB-4K2V` | `Br5` vs `CB-BF16` | `Br5` vs `Raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | 106.2 / 111.3 | 120.2 | 152.1 | 869.5 | 1.08× | 1.37× | 7.82× |
| `Llama-3.1-8B` | 252.3 / 267.5 | 319.4 | 361.2 | 2,984.2 | 1.19× | 1.35× | 11.16× |
| `Qwen3-8B` | 270.0 / 280.6 | 346.7 | 387.5 | 3,246.5 | 1.24× | 1.38× | 11.57× |

*Notes:*
- **Iso-memory comparison (`CB-4K2V`):** Comparing `Bridge-KV` against our `4K2V` CacheBlend implementation removes the 4.49× BF16 PCIe transfer advantage and isolates the gain from eliminating dense Layer-0 memory recomputation: **1.08×–1.24×** at 5% budget (**1.04×–1.13×** at 15%).
- **Whole-page `Br-NP` vs `Br-Pipe`:** Non-pipelined whole-page `Br5-NP` is consistently faster than 3-stage `Br5-Pipe` (`8.18×–12.02×` vs `Raw-Text`, `1.43×–1.44×` vs `CB-BF16-Pipe-5%`). Speedup columns above conservatively compare `Br-Pipe`.
- **Baselines:** `Raw-Text`, `CacheBlend`, and `EPIC` are local PyTorch implementations (no vLLM/SGLang continuous batching).

### 2. LongBench Multi-Doc QA (4K–8K, $N=150$/model, Token F1)

![LongBench 4K-8K Pooled F1 vs E2E TTFT p50 Pareto Frontier](assets/longbench_pareto.png)

| Model | `Static 4K2V` | `EPIC-15%` | `Query-Only 15%` | `Bridge-Dual 15%` | `CB-BF16-Pipe 15%` | `Raw-Text` | Raw Recovery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | 0.1777 | 0.2308 | 0.2227 | 0.2164 | **0.2374** | 0.3086 | 70.1% |
| `Llama-3.1-8B` | 0.3904 | 0.4151 | **0.4256** | 0.4246 | 0.4175 | 0.4779 | 88.8% |
| `Qwen3-8B` | 0.2359 | 0.3169 | 0.3225 | **0.3296** | 0.2993 | 0.4736 | 69.6% |

On `Qwen3-8B`, `Bridge-Dual-15%` improves over `Static 4K2V` significantly ($p_{\text{Holm}}=0.0040$), while pairwise F1 differences among `Bridge-Dual-15%`, `EPIC-15%`, `Query-Only-15%`, and `CB-BF16-Pipe-15%` are **not** statistically significant after Holm correction at $N=150$ ($p_{\text{Holm}}=1.0$).

---

## Systems Engineering Takeaways & Honest Negative Results

If you are building KV-cache systems or reading this from an ML systems perspective, these are the most useful findings from the repo — including what **did not** work:

### 1. Zero-Recompile Sparse Causal `FlexAttention`
Concatenating variable-length bridge tokens and query tokens into $[\text{Bridge}_M \mid \text{Query}_{T_q}]$ normally triggers PyTorch Dynamo recompilations whenever `(Q_LEN, KV_LEN)` changes. In [`src/chronokv/bridge_kv.py`](src/chronokv/bridge_kv.py), our module-level `mask_mod` reads a **persistent fixed-shape GPU position buffer** (`_FLEX_POS_BUF`, `_FLEX_MAX_Q_LEN = 16384`) paired with guarded shape checks (`128 <= n_cat <= 16384`, `total_cols >= 1024`, non-`None` `full_kv_indices`):
- **Result:** `0` Dynamo frame recompiles and `0` variable-`Q_LEN` recompiles across all three benchmarked models.
- **Latency:** **`1.26×–1.33×` faster** attention prefill than 4D boolean SDPA at 8K (`k=32`, 15% budget) with `100%` first-token exact match (`Qwen3-1.7B`: `159.3` vs `210.4 ms`; `Llama-3.1-8B`: `478.7` vs `605.2 ms`; `Qwen3-8B`: `489.6` vs `649.1 ms`).

### 2. `QK-Norm` × Scale Quantization Geometry
Pre-RoPE keys behave very differently across model families under 4-bit quantization. Naive **per-token** INT4 Key quantization collapses completely on `Qwen3-1.7B`:
- **Per-token INT4 failure (`Qwen3-1.7B`):** **`+10.62` PPL** (`29.19` vs `18.57`), **`-78.1 pp` CopyEM**, driven by extreme token kurtosis (**`40.02`** mean vs. `10.32–10.80` on Llama and `20.75` on `Qwen3-8B`, which shows elevated kurtosis without 4-bit collapse at `+0.02` PPL).
- **Fix:** Zero-copy layer-major **per-channel** INT4 $\mathbf{K}_{\text{pre}}$ ($g_k=256$) + per-token INT2 $\mathbf{V}$ ($g_v=32$) packed into a single 2-byte-aligned pinned blob preserves stitched BF16 PPL within **`-0.50` to `+0.11`** across all four models.

### 3. Why `torch.compile` Beat Our Custom Triton Kernel (and Why Whole-Page Beat Pipelining)
- **`torch.compile` vs. Triton (`k=32` unpack+RoPE `p50`):** Once we removed eager `.contiguous()` GPU copies and out-of-place HBM round-trips, per-$k$-warmed **in-place BF16 `torch.compile` (`6.30–8.20 ms`) beat our FP32-register Triton kernel (`7.51–9.24 ms`, `0.83×–0.89×`) by `11%–17%`**. We recommend `torch.compile` when BF16 RoPE and warmup are acceptable, and Triton (`4.48×–5.44×` vs `bf16_eager`, `11.45×–14.13×` vs `fp32_eager`, `max_abs_diff <= 0.00024`) when exact FP32 RoPE or zero Inductor warmup is required.
- **Whole-page `4K2V` vs. 3-stage pipelining:** At `k=32`, zero-copy `4K2V` assembly only takes `17.8–22.8 ms`. Splitting it into 3 pipeline stages adds more Python launch overhead than it hides (`0.0%` net H2D hidden; `+5.1–15.2 ms` slower). By contrast, 6-stage pipelining **does** pay off on 4.49× heavier BF16 pages (`24.5–33.2 ms` hidden at 5% budget). Whole-page `Br-NP` is therefore the default `4K2V` mode.

### 4. Honest Limits of Position-Independent Caching (PIC)
- **LongBench recovery & statistical power:** `Bridge-Dual-15%` recovers **`69.6%–88.8%`** of `Raw-Text` F1 (`-14.4 pp` gap on `Qwen3-8B`). Pairwise F1 margins over `EPIC-15%`, `Query-Only-15%`, and `CB-BF16-Pipe-15%` do not survive Holm correction at $N=150$ ($p_{\text{Holm}}=1.0$).
- **Decode remains BF16-bound:** Because `4K2V` unpacks to BF16 VRAM before attention, 16-token batched decode is unaccelerated — narrowing $B=8, k=32$ throughput gains vs. `CB-BF16-Pipe` to **`1.07×–1.11×`** (`2.98×–3.84×` vs `Raw-Text`). 22 GiB L4 VRAM also caps micro-batches at `max_mb = 2–4`.
- **Small-context overhead (`k=4`):** Including standalone BGE query encoding (`8.58–27.15 ms`), ChronoKV is at parity or slower (`0.81×–0.96×` vs `CB-BF16-Pipe`). At `k=16, B=8` on `Qwen3-1.7B`, `CB-BF16-Pipe-5%` (`4.64 req/s`) edges out `Br-5%` (`4.53 req/s`, `0.98×`).
- **Mid-context update recall on small models:** At 5% bridge budget, post-update recall is `0.80–1.00` on 8B models, but drops to **`0.40`** on `Qwen3-1.7B` (even though stale hallucination remains `0.00`).
- **4-hop variable tracking (`RULER vt`):** Under leak-free single-hop Retrieve-then-Stitch (`N=60`, `Llama-3.1-8B`), `Bridge-15%` drops below `EPIC-15%` and `Raw-Text` on 4-hop chains (`0.2500` vs `0.4500` / `0.3833` at 16K; `0.1500` vs `0.3167` / `0.2167` at 32K) because intermediate hops absent from the query receive less refresh than broad boundary recomputation.

---

## When to Use ChronoKV (vs. Prefix Caching / Sequential Caches)

| Workload | Best Fit | Why |
| :--- | :--- | :--- |
| Dynamic multi-doc RAG (permuted / arbitrary chunks) | **ChronoKV** | Order-agnostic Pre-RoPE pages reuse KV regardless of retrieval order. |
| Frequent mid-context edits / deletions | **ChronoKV** | $O(1)$ in-place page update (`6.29×–9.46×` mean speedup, `0.00` stale hallucination). |
| Host-RAM-limited cold document pools (4K–8K+) | **ChronoKV** | `4.49×` pinned host-RAM compression (`510–656` vs `113–146` 8K docs in 128 GiB). |
| Static system prompts / append-only multi-turn chat | **vLLM / SGLang Prefix Caching** | Exact prefix hits give zero recomputation plus continuous batching. |
| Very short contexts ($k \le 4$) | **Prefix Caching / Full Prefill** | Query BGE encoding overhead negates PIC savings at 1K tokens. |
| Monolithic long docs or 4-hop tracking chains | **Sequential KV Cache / Full Prefill** | Avoids PIC's LongBench gap (`69.6%–88.8%` recovery) and 4-hop `RULER vt` drop. |

---

## Quickstart

Minimal Python usage (CPU mock or any HuggingFace CausalLM):

```python
import torch
from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    TinyMockCausalLM,
    encode_text,
)

llm = TinyMockCausalLM(num_layers=4, d_llm=128, num_heads=4, num_kv_heads=2)
tok = MockTokenizer()
router = BGE4SpanRouter(is_mock=True)
cfg = ChronoKVConfig(
    page_size=64,
    bridge_ratio=0.15,
    use_triton_kernel=False,
    use_flex_attention=False,
    pin_host_memory=False,
)

system = ChronoKVSystem(llm, tok, router, cfg, device=torch.device("cpu"))
pages = [
    encode_text("Doc A: server port is 8080.", tok),
    encode_text("Doc B: backup region is us-west.", tok),
]
book = system.encode_book(pages)

# In-place O(1) page update without touching other pages
system.update_page(
    book,
    page_idx=0,
    new_page_token_ids=encode_text("Doc A: server port is 9090.", tok),
)
```

---

## Repository Layout

```text
chronokv-research/
├── src/chronokv/          # Core library (Bridge-KV, 4K2V store, Triton/compile kernels, baselines)
├── scripts/               # Evaluation runners, figure generation, and eval JSON summarizer
├── evals/                 # Raw NVIDIA L4 evaluation logs (JSON)
├── paper/                 # Preprint LaTeX source, figures, and compiled PDF (paper/main.pdf)
├── assets/                # High-res PNG charts rendered from paper/figures/
└── tests/                 # CPU unit/parity tests and GPU-marked kernel tests
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for internal data layouts, salience equations, and mask semantics.

---

## Running Evaluations & Summaries

```bash
# Summarize logged L4 metrics from evals/
python3 scripts/summarize_evals.py

# Regenerate PDF figures from evals/
python3 scripts/generate_figures.py

# Run CPU mock smoke tests of the evaluation suites
python3 scripts/eval_benchmark_suite.py --mock --out-dir /tmp/chronokv_bench_mock
python3 scripts/eval_qknorm_ablation.py --mock --out-dir /tmp/chronokv_qknorm_mock
python3 scripts/eval_multidoc_scaling.py --mock --out-dir /tmp/chronokv_multidoc_mock
```

---

## Citation

```bibtex
@article{fikru2026chronokv,
  title   = {{ChronoKV}: Single-Pass Query-Fused Cross-Block Bridging over Sub-Byte Pre-{RoPE} {KV} Memory},
  author  = {Fikru, Ariel},
  year    = {2026},
  url     = {https://github.com/arielfikru/chronokv-research}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).

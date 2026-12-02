# ChronoKV

Position-independent Pre-RoPE KV caching for frozen LLMs, combining layer-major `4K2V` bit-packed pinned storage (per-channel INT4 keys, per-token INT2 values) with single-pass query-fused cross-page bridging via `FlexAttention`.

## What It Does

Standard prefix caching breaks when a document in the middle of a multi-document prompt changes or reorders. Full KV recomputation avoids staleness but scales linearly with context length. ChronoKV stores each 256-token page independently in Pre-RoPE `4K2V` format (~4.49x smaller than BF16 in host RAM), unpacks and applies target-position RoPE on the fly, and selectively recomputes a small subset of cross-page bridge tokens (5%–15%) fused with query prefill in a single forward pass.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q tests/
```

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
system.update_page(book, page_idx=0, new_page_token_ids=encode_text("Doc A: server port is 9090.", tok))
```

## Benchmarks (NVIDIA L4, Frozen Backbones)

All numbers are summarized directly from [`evals/`](evals/) via `python3 scripts/summarize_evals.py`.

### 1. 8K Cold-Pool TTFT Scaling ($k=32$ pages, p50 ms)

| Model | `Br-5%` (NP / Pipe) | `CB-4K2V-5%` (iso-mem) | `CB-BF16-Pipe-5%` | `Raw-Text` (HF eager) | `Br5` vs `CB-4K2V` | `Br5` vs `CB-BF16` | `Br5` vs `Raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | 106.2 / 111.3 | 120.2 | 152.1 | 869.5 | 1.08x | 1.37x | 7.82x |
| `Llama-3.1-8B` | 252.3 / 267.5 | 319.4 | 361.2 | 2,984.2 | 1.19x | 1.35x | 11.16x |
| `Qwen3-8B` | 270.0 / 280.6 | 346.7 | 387.5 | 3,246.5 | 1.24x | 1.38x | 11.57x |

*Notes:*
- **Iso-memory comparison (`CB-4K2V`):** Comparing `Bridge-KV` against our 4K2V CacheBlend implementation removes the 4.49x BF16 PCIe transfer advantage and yields **1.08x–1.24x** at 5% budget (**1.04x–1.13x** at 15%).
- **Small context ($k=4$):** ChronoKV is at parity or slower (`0.81x–0.96x`) once BGE query encoding is included.
- **Baselines:** `Raw-Text`, `CacheBlend`, and `EPIC` are local PyTorch implementations (no vLLM/SGLang continuous batching).

### 2. LongBench Multi-Doc QA (4K–8K, $N=150$/model, Token F1)

| Model | `Static 4K2V` | `EPIC-15%` | `Query-Only 15%` | `Bridge-Dual 15%` | `CB-BF16-Pipe 15%` | `Raw-Text` | Raw Recovery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | 0.1777 | 0.2308 | 0.2227 | 0.2164 | **0.2374** | 0.3086 | 70.1% |
| `Llama-3.1-8B` | 0.3904 | 0.4151 | **0.4256** | 0.4246 | 0.4175 | 0.4779 | 88.8% |
| `Qwen3-8B` | 0.2359 | 0.3169 | 0.3225 | **0.3296** | 0.2993 | 0.4736 | 69.6% |

Pairwise F1 differences between `Bridge-Dual-15%`, `EPIC-15%`, `Query-Only-15%`, and `CB-BF16-Pipe-15%` are not statistically significant after Holm correction at $N=150$ ($p_{\text{Holm}}=1.0$).

### 3. Kernel & Serving Tradeoffs (L4, 22 GiB)

- **`torch.compile` vs Triton:** Per-$k$-warmed in-place BF16 `torch.compile` unpack+RoPE (`6.30–8.20 ms` at $k=32$) is **11%–17% faster** than the custom FP32-register Triton kernel (`7.51–9.24 ms`).
- **Decode & VRAM limits:** Unpacking to BF16 leaves decode unaccelerated (`1.07x–1.11x` batched throughput vs `CB-BF16-Pipe` at $B=8, k=32$), and 22 GiB VRAM caps micro-batches at `max_mb = 2–4`.
- **Mid-context updates:** Mean speedup over linear suffix recomputation across positions `{0, 8, 16, 24, 31}` is `6.29x–9.46x` (up to `18.7x` at index 0, but `0.85x–0.88x` slower at the tail index 31). Post-update recall at 5% budget is `0.80–1.00` on 8B models and `0.40` on `Qwen3-1.7B`.
- **Multi-hop tracking:** On Retrieve-then-Stitch RULER variable tracking (16K/32K), `Bridge-15%` trails `EPIC-15%` and `Raw-Text` on 4-hop chains.

## Repository Layout

```text
chronokv-research/
├── src/chronokv/          # Core library (Bridge-KV, 4K2V store, Triton/compile kernels, baselines)
├── scripts/               # Evaluation runners, figure generation, and eval JSON summarizer
├── evals/                 # Raw NVIDIA L4 evaluation logs (JSON)
├── paper/                 # Preprint LaTeX source and PDF
└── tests/                 # CPU unit/parity tests and GPU-marked kernel tests
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for internal data layouts and mask semantics.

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

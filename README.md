# ChronoKV

**Single-Pass Query-Fused Cross-Block Bridging over Sub-Byte Pre-RoPE KV Memory**

ChronoKV is a training-free position-independent Pre-RoPE KV caching system for frozen LLMs that combines (1) **Zero-Layer-0 Hybrid Neural-Lexical `Bridge-KV`**—eliminating dense Layer-0 memory recomputation and fusing selective cross-page bridging with query prefill in a single weight-read pass via zero-recompile `FlexAttention` `BlockMask`s—and (2) **Zero-Copy Layer-Major `4K2V` Pinned Storage**, extending per-channel INT4 $\mathbf{K}_{\text{pre}}$ / per-token INT2 $\mathbf{V}$ quantization to Pre-RoPE pages ($4.49\times$ pinned host-RAM compression). Evaluated on NVIDIA L4 across four frozen models (`Qwen3-1.7B`, `Llama-3.2-3B`, `Llama-3.1-8B`, `Qwen3-8B`), ChronoKV achieves $7.82\times\text{--}11.57\times$ E2E TTFT speedup over full prefill at 8K context (up to $8.18\times\text{--}12.02\times$ with whole-page non-pipelined assembly), $1.20\times\text{--}1.38\times$ speedup over 6-stage pipelined BF16 `CacheBlend`, and $6.29\times\text{--}9.46\times$ faster $O(1)$ mid-context updates over rectangular-causal prefix caching.

---

## Key Results (NVIDIA L4, Frozen Backbones)

All numbers below match the raw evaluation logs in [`evals/`](evals/) and can be checked with `python3 scripts/verify_results.py`.

### 1. Cold-Pool 256-Page E2E TTFT Scaling ($k = 4 \to 32$, p50 ms)

From [`evals/longbench_and_serving/benchmark_master_summary.json`](evals/longbench_and_serving/benchmark_master_summary.json) (10 repeats/point, randomized group order, distinct cold subset per arm, 6-stage loading-recomputation pipelined `CB-BF16-Pipe`):

| Model | $k$ (Tokens) | `4K2V` / `BF16` Asm | `Br-5%` (**NP** / Pipe) | `CB-BF16-5%` (Async / Pipe) | `Br-15%` (**NP** / Pipe) | `CB-BF16-15%` (Async / Pipe) | `Raw-Text` | `Br5` Pipe vs. `CBP5` (Upstr. / Stand.) | `Br5` / `Br15` vs. Raw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | 16 (4K) | 9.2 / 37.8 ms | **71.9** / 72.9 | 95.7 / 76.1 | **86.5** / 88.5 | 114.3 / 103.6 | 366.1 ms | 1.04× / 0.93× | 5.02× / 4.13× |
| `Qwen3-1.7B` | 32 (8K) | 17.8 / 74.7 ms | **106.2** / 111.3 | 176.6 / 152.1 | **175.7** / 179.4 | 245.1 / 219.2 | 869.5 ms | **1.37×** / **1.27×** | **7.82×** / **4.85×** |
| `Llama-3.1-8B` | 16 (4K) | 10.6 / 43.5 ms | **145.2** / 149.9 | 204.4 / 189.2 | **276.8** / 289.6 | 334.4 / 322.7 | 1,471.7 ms | 1.26× / 1.19× | 9.82× / 5.08× |
| `Llama-3.1-8B` | 32 (8K) | 20.3 / 85.7 ms | **252.3** / 267.5 | 385.9 / 361.2 | **497.7** / 503.2 | 618.3 / 601.4 | 2,984.2 ms | **1.35×** / **1.31×** | **11.16×** / **5.93×** |
| `Qwen3-8B` | 16 (4K) | 11.8 / 49.1 ms | **152.3** / 155.7 | 217.1 / 199.9 | **286.8** / 299.9 | 350.4 / 338.6 | 1,557.5 ms | 1.28× / 1.09× | 10.00× / 5.19× |
| `Qwen3-8B` | 32 (8K) | 22.8 / 96.8 ms | **270.0** / 280.6 | 420.7 / 387.5 | **511.0** / 515.7 | 657.9 / 632.0 | 3,246.5 ms | **1.38×** / **1.26×** | **11.57×** / **6.29×** |

- **Whole-Page `Br-NP` vs. 3-Stage `Br-Pipe`:** Because zero-copy `4K2V` assembly at $k=32$ takes only `17.8–22.8 ms` (matching our kernel microbenchmark's `18.1–23.1 ms`), whole-page non-pipelined `Br-NP` consistently outperforms 3-stage `Br-Pipe` (`0.0%` net H2D hidden), reaching **`1.43×–1.44×`** over `CB-BF16-Pipe-5%` and **`8.18×–12.02×`** over `Raw-Text`.
- **Zero-Recompile `FlexAttention`:** `1.26×–1.33×` faster than 4D boolean SDPA at $k=32$ with `100%` first-token match and `0` Dynamo frame recompiles across fixed and variable query lengths.

### 2. Real 4K–8K LongBench Multi-Doc QA ($N = 150$/model)

| Arm (`15%` unless noted) | `Qwen3-1.7B` F1 (p50 ms) | `Llama-3.1-8B` F1 (p50 ms) | `Qwen3-8B` F1 (p50 ms) |
| :--- | :---: | :---: | :---: |
| `Static 4K2V` ($M=0$) | 0.1777 (77.5 ms) | 0.3904 (134.7 ms) | 0.2359 (144.4 ms) |
| `EPIC-15%` (Boundary) | 0.2308 (177.7 ms) | 0.4151 (491.9 ms) | 0.3169 (518.7 ms) |
| `Query-Only 15%` | 0.2227 (192.3 ms) | **0.4256** (499.1 ms) | 0.3225 (527.0 ms) |
| **`Bridge-Dual 15%`** | 0.2164 (194.0 ms) | **0.4246** (506.7 ms) | **0.3296** (531.4 ms) |
| `CB-BF16-Pipe 15%` | **0.2374** (235.7 ms) | 0.4175 (597.2 ms) | 0.2993 (630.5 ms) |
| `Raw-Text` (Full Prefill) | 0.3086 (903.8 ms) | 0.4779 (2,992.9 ms) | 0.4736 (3,177.6 ms) |

- On `Qwen3-8B`, `Bridge-Dual-15%` ranks #1 among all 11 KV-reuse arms ($p_{\text{Holm}}=0.0040$ vs. Static) at `1.19×` lower latency than `CB-BF16-Pipe-15%`, though recovering `69.6%` of `Raw-Text` (`-14.4 pp` gap) compared to `88.8%` on `Llama-3.1-8B`. Pairwise margins vs. `EPIC-15%` and `CB-BF16-Pipe-15%` do not reach Holm significance at $N=150$ ($p_{\text{Holm}}=1.0$).

### 3. Systems: $O(1)$ Updates, Batched Serving & 2×2 QK-Norm Kernels

| Model | $O(1)$ Update vs. Prefix Cache ($k=32$) | Hit / Stale Halluc. | $B=8$ ($k=32$) `Br5` vs. `CBP5` / `Raw` | 128 GiB RAM (`4K2V` vs. `BF16`) | Unpack+RoPE p50 (`compile` vs. Triton) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` | **73.6** vs. 462.8 ms (**6.29×**) | 0.40 / **0.00** | **2.50** vs. 2.32 / 0.84 req/s | **656** vs. 146 docs | **6.30 ms** vs. 7.51 ms |
| `Llama-3.1-8B` | **165.1** vs. 1,562.0 ms (**9.46×**) | **1.00** / **0.00** | **1.03** vs. 0.93 / 0.27 req/s | **574** vs. 128 docs | **7.11 ms** vs. 8.55 ms |
| `Qwen3-8B` | **179.4** vs. 1,696.9 ms (**9.46×**) | **0.80** / **0.00** | **0.96** vs. 0.87 / 0.25 req/s | **510** vs. 113 docs | **8.20 ms** vs. 9.24 ms |

### Empirical Tradeoffs & Limitations
- **In-Place BF16 `torch.compile` vs. Triton:** Per-$k$-warmed in-place BF16 `torch.compile` (`6.30–8.20 ms`) outperforms our FP32-register Triton kernel (`7.51–9.24 ms`, `0.83×–0.89×`) by `11%–17%` and is the recommended default when BF16 RoPE and warmup are acceptable.
- **Decode Amdahl Limit & VRAM Micro-Batch Cap:** Unpacking `4K2V` to BF16 VRAM leaves 16-token batched decode unaccelerated (`1.07×–1.11×` vs. `CB-BF16-Pipe` at $B=8, k=32$; `0.98×` at $k=16$ on `Qwen3-1.7B` due to in-timer `q_bge`), and 22 GiB L4 VRAM caps micro-batches (`max_mb = 2–4`), plateauing throughput from $B=4 \to 8$.
- **Structural Stale-Hallucination Guarantee:** `0.00` stale hallucination on overwritten pages holds by construction of in-place page deletion; post-update recall at 5% budget is `0.80–1.00` on 8B models and `0.40` on `Qwen3-1.7B`.
- **Multi-Hop Variable Tracking:** Under leak-free single-hop retrieval on Retrieve-then-Stitch `RULER vt` (16K/32K, 1K active window), `Bridge-15%` underperforms `EPIC-15%` and `Raw-Text` on 4-hop variable chains.

---

## Repository Structure

```text
chronokv-research/
├── src/chronokv/                  # Core library (Bridge-KV, 4K2V store, Triton/compile kernels, baselines)
├── scripts/
│   ├── eval_benchmark_suite.py    # Cold-pool scaling, LongBench 4K-8K, Paraphrase QA, O(1) update, serving
│   ├── eval_qknorm_ablation.py    # 2x2 QK-Norm x Scale diagnostic, WikiText-2 PPL, kernel benchmarks
│   ├── eval_multidoc_scaling.py   # High-power HotpotQA (N=300) & Retrieve-then-Stitch RULER 16K/32K
│   ├── generate_figures.py        # Generates paper/figures/*.pdf directly from evals/ JSON logs
│   └── verify_results.py          # Verifies paper/main.tex tables against evals/ JSON logs
├── evals/
│   ├── longbench_and_serving/     # NVIDIA L4 scaling, LongBench, Paraphrase, O(1) update, serving logs
│   ├── qknorm_ablation/           # 4-model 2x2 QK-Norm x Scale, PPL, and kernel benchmark logs
│   └── multidoc_scaling/          # HotpotQA N=300 & RULER 16K/32K logs
├── paper/                         # arXiv preprint source (main.tex, references.bib, figures/, main.pdf)
└── tests/                         # Deterministic CPU unit & mathematical parity tests
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for detailed technical specifications.

---

## Quickstart & Reproducibility

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run deterministic CPU unit & mathematical parity tests (no GPU required)
pytest -q tests/

# Verify all headline numbers in paper/main.tex against evals/ JSON logs
python3 scripts/verify_results.py

# Regenerate vector PDF figures from evals/ JSON logs
python3 scripts/generate_figures.py

# Dry-run evaluation suites in CPU mock mode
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

MIT License — Copyright (c) 2026 Ariel Fikru. See [`LICENSE`](LICENSE).

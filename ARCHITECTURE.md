# ChronoKV Technical Specification

## 1. Problem Statement: The Page-Independence Duality

Block-independent Pre-RoPE KV caches store each fixed-length document/memory page ($P_i$, up to 256 tokens) independently as `[SINK | P_i]` prior to applying rotary position embeddings (RoPE). This unlocks:
- **$O(1)$ Deterministic Page Invalidation/Update:** Modifying page $P_j$ re-encodes only $P_j$ (`update_page` in `src/chronokv/system.py`) without invalidating downstream cached pages—avoiding the $O(k - j)$ suffix invalidation cascade of prefix caching (`6.29×–9.46×` faster mean mid-context update at `k=32` against FlexAttention rectangular-causal prefix caching, with `0.00` stale-value hallucination rate).
- **Sub-Byte Host-RAM Compression ($4.49\times$):** Per-channel INT4 $\mathbf{K}_{\text{pre}}$ ($g_k=256$) and per-token INT2 $\mathbf{V}$ ($g_v=32$) packed into a single 2-byte-aligned layer-major pinned host blob (`6.24–8.02 MiB/page` vs. `28.0–36.0 MiB/page` in BF16).

However, independent page encoding introduces three systems bottlenecks on frozen LLMs:
1. **Cross-Page Relational Blindness & Boundary Pseudo-Sinks:** Independently encoded pages $P_1 \dots P_{k-1}$ attend only to their local `[SINK | P_i]` prefix, losing cross-page entity links and inducing false pseudo-sink activations on leading page tokens.
2. **Eager Unpack & RoPE Overhead:** Multi-pass PyTorch tensor unpacking and HBM round-trips bottleneck time-to-first-token (TTFT).
3. **Dense Attention Mask Overhead:** Materializing an $O((M+T_q)(T_{\text{mem}}+T_q))$ 4D boolean mask slows single-pass sparse causal attention at `4K–8K+` contexts.

---

## 2. Core System Mechanisms (Frozen Backbones)

### 2.1 Zero-Layer-0 Hybrid Neural-Lexical `Bridge-KV` (`src/chronokv/bridge_kv.py`)

Given stitched active pages $[S, P_0, P_1, \dots, P_{k-1}]$ of length $T_{\text{mem}}$, query tokens $Q$ of length $T_q$, and an uncapped recomputation ratio $\rho \in (0, 1)$ yielding budget $M = \max(M_{\min}, \lceil \rho T_{\text{mem}} \rceil)$ strictly within stitched pages $P_1 \dots P_{k-1}$:

1. **Structural Elimination of Dense Layer-0 Recomputation:** Because Layer-0 Pre-RoPE $(\mathbf{K}^{(0)}_{\text{pre}}, \mathbf{V}^{(0)})$ are point-wise projections of individual token embeddings with zero cross-page attention dependence, running a full-context Layer-0 forward pass over all $T_{\text{mem}}$ memory tokens (as in `CacheBlend`, Yao et al., EuroSys 2025) is unnecessary for identifying cross-page bridge tokens.
2. **Unified Additive Salience Equation (`select_bridge_token_indices`):** Every candidate position $t \in [p_1, T_{\text{mem}})$ receives a single additive salience score followed by a global $\text{TopK}(M)$ selection (sorted ascending):
   $$\text{score}(t) = z\!\left(\text{Layer0\_QK}(t)\right) + w_{\text{bge}}\, z\!\left(\text{BGE\_4Span}(s(t))\right) + \text{Lexical\_IDF\_Clause}(t) + \text{Boundary\_Ramp}(t) + \text{Mutated\_Span}(t)$$
   - **Neural Layer-0 Q·K Salience:** Projects only query content tokens through Layer-0 (`q_proj` + optional `q_norm` + RoPE at $[T_{\text{mem}}, T_{\text{mem}} + T_q)$), computes max-pooled scaled dot-product logits over $\mathbf{K}^{(0)}_{p_1:T_{\text{mem}}}$, and z-scores across candidate tokens.
   - **Cached BGE 4-Span Semantic Salience ($w_{\text{bge}} = 0.85$):** Reuses the 4-span normalized BGE keys already stored per page for routing (`[k-1, 4, D_bge]`), computes cosine similarity against the query BGE embedding (amortized/free when an upstream BGE retriever already encoded the query), z-scores across all $4(k-1)$ spans, and adds $0.85 \cdot z_{\text{span}}$ to tokens in each quarter-page span.
   - **Proportional-Peak Delimiter-Bounded Lexical-IDF Clause Bridging:** Computes sharp-IDF weights $\text{idf}^{2.5}$ for query tokens with frequency $1 \le f \le \max(4, \lfloor 0.04 N_{\text{cand}} \rfloor)$, smooths with a 7-token cluster window (`tok_bonus + 0.65 * cluster_score`), selects up to `max_peaks = clip(round(M / 32), 3, 16)` peaks separated by $\ge 16$ tokens, and expands each peak to `[-5, +22]` clipped to sentence/newline delimiters and containing page bounds (`+1.65 * min(3.5, peak_w)` over the clause, `+0.75 * min(3.5, peak_w)` at the peak). Uses pre-cached CPU token lists (`full_mem_ids_cpu`) to avoid full-sequence GPU$\to$CPU token transfers (retaining only small top-$k$ scalar/index sync).
   - **Calibrated Boundary Sink-Reset Ramp:** Adds `0.55 * anchor_bonus * linspace(1.25, 0.85, b_len)` over the first $b_{\text{len}} = \text{clip}(\text{round}(0.15 M / (k - 1)), 2, 8)$ leading tokens of each stitched page $P_1 \dots P_{k-1}$ (`anchor_bonus = 1.50` default). Capping `b_len <= 8` neutralizes independent-encoding pseudo-sinks without starving query-salient passages on 8K (`k=32`) multi-doc QA.
   - **$O(1)$ Mutated-Span Priority:** Any local span modified via `update_page` receives `+2.20 * anchor_bonus` priority.
   - **Six Isolated Ablation Modes:** `"dual"` (full), `"boundary_only"` (`EPIC / LegoLink`, Hu et al., ICML 2025), `"layer0_qk_only"`, `"semantic_only"` (Layer-0 Q·K + BGE 4-span, zero lexical), `"lexical_idf_only"`, and `"query_only"` (all query signals, zero boundary ramp).
3. **Zero-Recompile `FlexAttention` Single-Pass Query Fusion (`apply_query_fused_bridge_and_prefill`):**
   - Concatenates sorted bridge tokens and query tokens into $[\text{Bridge}_M \mid \text{Query}_{T_q}]$ of length $N_{\text{cat}} = M + T_q$ (also supporting $M=0$ for unified `Static 4K2V` execution).
   - Enforces exact causal isolation `kv_idx <= pos_cat[q_idx]` via a module-level `FlexAttention` `BlockMask` (`_global_sparse_causal_mask_mod`) reading a persistent fixed-shape GPU buffer `_FLEX_POS_BUF` (`_FLEX_MAX_Q_LEN = 16384`), guarded by `128 <= n_cat <= 16384`, `total_cols >= 1024`, and `block_mask.full_kv_indices is not None` so `torch.compile(flex_attention, dynamic=True)` records `dynamo_frame_compiles_delta == 0` AND `dynamo_var_qlen_compiles_delta == 0` across variable `(Q_LEN, KV_LEN)` shapes (`1.26×–1.33×` faster attention prefill than 4D boolean SDPA at `k=32`, `100%` first-token match), with `reset_flex_attention_cache()` between backbones and exact 4D SDPA fallback for small sequences or CPU.
   - Reads frozen LLM weights from HBM **exactly once** across layers $0 \dots L-1$ (`< 1e-4` logit parity with sequential 2-pass bridging + prefill, verified in `tests/test_bridge_kv_and_system.py`).

### 2.2 Equalized Single-Pass Baselines (`src/chronokv/baselines.py`)

Every KV-reuse baseline executes on the **same single-pass query-fused engine** with matched `populate_cache` semantics:
- **`EPIC (LegoLink)` (`selection_mode="boundary_only"`):** Zero Layer-0 pass, 100% of budget $M$ allocated evenly to leading tokens of stitched pages $1 \dots k-1$.
- **Equalized Single-Pass & 6-Stage Pipelined `CacheBlend` (`apply_cacheblend_fused_prefill`, `apply_cacheblend_pipelined_prefill`):** Evaluated in **4K2V**, **Async Native BF16**, and **6-Stage Loading-Recomputation Pipelined Native BF16** (`BF16KVPage`, Yao et al., EuroSys 2025) controls. `apply_cacheblend_pipelined_prefill` enqueues Layer `[1, 2)` for Layer-1 HKVD V-drift followed by 5 balanced layer-range chunks across `[2, L)` on `copy_stream` with per-stage CUDA events—hiding `24.5–33.2 ms` of BF16 H2D behind Layer-0 dense prefill and Layers $1 \dots L-1$ sparse recomputation (`< 1e-4` logit parity with non-pipelined `apply_cacheblend_fused_prefill`, verified in `tests/test_bridge_kv_and_system.py`).

### 2.3 Zero-Copy Layer-Major Pinned Blobs, Fused Unpack+RoPE & Multi-Stage Layer-Range Pipelining (`src/chronokv/quant_store.py`, `src/chronokv/kernels/triton_kivi_rope.py`)

- **Zero-Copy Layer-Major Single-Blob Pinned Storage:** Each `BitPackedKVPage` packs `k_packed` (`uint4` per-channel $\mathbf{K}_{\text{pre}}$), `v_packed` (`uint2` per-token $\mathbf{V}$), and FP16 `(scale, min)` metadata into a contiguous 2-byte-aligned `[L, layer_stride]` pinned host buffer (`4.49×` compression vs. BF16 KV), slicing scale/min views via zero-copy `.view(torch.float16).unflatten(1, ...)` (zero GPU `.contiguous()` copies; verified `k_scale.data_ptr() == layer_blobs.data_ptr()` in `tests/test_quant_and_triton_parity.py`). `BF16KVPage` mirrors this exact layout for Native BF16 controls.
- **Fused Unpack+RoPE Backends:** Overlaps async single-DMA PCIe H2D on a persistent CUDA transfer stream (with `record_stream` safety and immediate `staged[idx] = None` release) with either:
  - **In-place/strided BF16 `torch.compile` Inductor (`6.30–8.20 ms` `p50` at `k=32`, `max_abs_diff <= 0.01562`):** Recommended default backend when BF16 RoPE and per-shape warmup are acceptable.
  - **2D Register-Tiled Triton Kernel (`7.51–9.24 ms` `p50` at `k=32`, `4.48×–5.44×` vs. `bf16_eager`, `11.45×–14.13×` vs. `fp32_eager`, `0.83×–0.89×` vs. BF16 `torch.compile`):** Reads strided scale tensors directly via `ks_layer_stride`/`vs_layer_stride` and preserves exact FP32 RoPE (`max_abs_diff <= 0.00024`, `1.000` first-token match) with zero Inductor compilation warmup.
- **3-Stage Balanced Layer-Range Pipelining (`apply_layer_pipelined_bridge_and_prefill`):** Pre-allocates `[L, H_kv, T_mem, D]` GPU KV buffers and partitions layers into 3 balanced stages (`[0, split_l)` ~12% startup + 2 remaining chunks) with per-stage CUDA events. On `4K2V`, whole-page zero-copy double-buffered assembly (`17.8–22.8 ms` at `k=32`) is already fast enough that 3-stage Python launch overhead slightly exceeds overlap (`+5.1–15.2 ms`, `0.0%` net H2D hidden), whereas on `4.49×` heavier BF16 pages 6-stage pipelining hides `24.5–33.2 ms` of H2D latency at 5% budget (`16.9–25.9 ms` at 15%). Whole-page non-pipelined `Br-NP` is therefore the default `4K2V` mode (`enable_layer_pipelining=False` in `ChronoKVConfig`).

### 2.4 Observational Cross-Family `2×2 QK-Norm × Scale` Grid (`src/chronokv/config.py`)

- `Qwen/Qwen3-1.7B` (Small, Per-Head RMS QK-Norm)
- `Qwen/Qwen3-8B` (Large, Per-Head RMS QK-Norm)
- `unsloth/Llama-3.2-3B-Instruct` (Small, No QK-Norm)
- `unsloth/Meta-Llama-3.1-8B-Instruct` (Large, No QK-Norm)

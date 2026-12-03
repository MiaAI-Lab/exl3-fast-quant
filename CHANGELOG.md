# Changelog

All notable changes to `exl3-fast-quant` are documented in this file.

---

## [v1.1.0] - 2026-12-03

Faster **and** higher-quality EXL3 quantization (100% standard EXL3 format, zero inference overhead), verified on `NVIDIA GB10 (sm_121)` with real `Inkling-2-Mini-Derisked` NVFP4 expert weights (`2304×1152`) and outlier-channel Hessians.

### Quality Improvements (Zero Inference Cost)
- **Fixed upstream `argmin_cost()` off-by-1 bug (`quantize_tiles_kernel.cuh`)**: After `forward(128, -1)` completes step `i = 255`, the final-step costs reside in `temp_costs`, while `temp_costs_inc` holds step `i = 254`. Upstream EXL3 read `temp_costs_inc`, feeding an off-by-1 edge into `backward(128, false, ...)`. Reading `temp_costs` reduces tile MSE by **-0.20% at `K=2`** (`-0.20%` held-out `out_S`), **-0.12% at `K=3`**, and **-0.04% at `K=4`** at **0.00 ms** cost.
  - *Opt-in legacy compatibility:* compile with `-DEXL3_EXACT_UPSTREAM_ARGMIN_BUG` to reproduce upstream's exact off-by-1 read if strict bit-for-bit parity against unpatched `exl3` is needed.
- **Post-LDLQ closed-form optimal `sv` rescaling (`quantize.py`)**: After LDLQ fixes trellis indices, computes the exact Hessian-optimal per-column multiplier $\alpha_j = (A_j^T H B_j) / (A_j^T H A_j)$ in right-Hadamard space and folds it into `sv` (`sv *= alpha`, clamped to `[0.5, 2.0]`). Reduces `proxy_err` by **-0.53% to -0.68%** and held-out `out_S` by **-0.07% to -0.09%** across `K = 2, 3, 4` at ~2 ms/expert. Controlled by `quant_args["post_ldlq_sv"]` (default `True`).

### Speed Improvements (On Top of v1.0.0)
- **Warm-started fast `g_scale_search_batch` (`quantize.py`)**: Searches a 5-point fine grid directly around `shared_in["g"]` (or the `K`-specific prior `0.98 / 0.94 / 1.00` for `K = 2 / 3 / 4`), automatically falling back to the full 10-point coarse + 5-point fine grid for any tensor whose optimum hits a boundary (`best == 0` or `4`). **1.55×–1.59× faster** scale search (**+11–13% end-to-end speedup** on top of v1). Controlled by `quant_args["fast_g_scale"]` (default `True`).
- **Vectorized `block_trace` (`quantize.py`)**: Computes `((B @ A) * A).sum().item()` directly with automatic fallback to column-blocked `einsum` on OOM. **2.4×–3.5× faster** (`max_rel_diff = 2.5e-6`).
- **8-wide (`4 × half2`) `quantize_tiles` for `K = 2, 3` (`quantize_tiles_kernel.cuh`)**: Vectorized `uint4` (128-bit) `temp_costs` stores and `uint16_t`/`uint32_t` packed `temp_edges` stores with zero register spills (`REG:64, STACK:0` for `K=2`; `REG:40, STACK:0` for `K=3`). **+2.5% faster** kernel (`K=4` stays 4-wide to avoid register spilling).

### Combined v1.1.0 vs v1.0.0 Results (16 Real `Inkling-2-Mini` Experts, `NVIDIA GB10`)
- `K=2`: **1.13× faster** (`19.22s → 17.08s`), **`proxy_err` -0.49%**, **held-out `out_S` -0.22%**
- `K=3`: **1.11× faster** (`15.70s → 14.14s`), **`proxy_err` -0.63%**, **held-out `out_S` -0.05%**
- `K=4`: **1.11× faster** (`15.63s → 14.07s`), **`proxy_err` -0.56%**

See [`proof/v2_spark5_research.json`](proof/v2_spark5_research.json) for full benchmark records (including tested & rejected ideas: shortened Pass-1 warmup, Hessian-weighted `g_scale`, and 2-pass LDLQ).

---

## [v1.0.0] - 2026-12-03

Initial open-source release:
- Bit-packed `temp_edges` (`uint8_t*`), branchless `half2` `__hlt2_mask` + `LOP3` argmin, 4-wide per thread, pass-1 dead-store skip, parallel `backward()` decode, `sm_120` occupancy & wave tuning, and missing `cb == 3` (`TrellisMX`) linear-step fast path (**1.83×–2.47× faster** `quantize_tiles`, **291/291** bit-exactness cases passed with `0` diffs).
- Per-`H_data` locks + thread-local `torch.Generator` (fixing multi-GPU RNG race; **0** tensor diffs across concurrent 2-GPU runs), vectorized `block_ldl` and `blockwise_preapply_had_l_/r_`, and `id(H_data)` grouping in `quantize_exl3_batch` (**1.78×–2.04× faster** end-to-end 2-layer 587B-expert MoE conversion, **-5.65 GiB** peak VRAM at `--chunk 24`).

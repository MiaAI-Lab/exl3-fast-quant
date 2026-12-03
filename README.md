# exl3-fast-quant

![exl3-fast-quant](assets/banner.png)

**Bit-exact CUDA & Python speedups for ExLlamaV3 (EXL3) quantization — 1.8×–2.5× faster with zero quality regression.**

This repository contains drop-in optimizations (and a unified `git apply` patch) for `exllamav3`'s trellis quantizer (`quantize_tiles` CUDA kernel + `quantize.py` LDLQ / multi-GPU pipeline). Every CUDA kernel change is verified **100% bit-exact** (`idx_diff == 0`, `max_w_diff == 0.0`) across all 32 `(K, codebook)` instantiations (`K = 1..8`, `cb = 0..3`).

Works for **any model/architecture** quantized with ExLlamaV3 (dense or MoE: Llama, Qwen, DeepSeek, GLM, Inkling, etc.).

---

## Headline Results (2× RTX PRO 6000 Blackwell, `sm_120`)

| Benchmark | Baseline | Optimized | Speedup / Delta |
|---|---:|---:|---:|
| **`quantize_tiles` K=2** (4,608 tiles, `mcg`) | `103.32 ms` | **`41.82 ms`** | **2.47× faster** (`0` bit diffs) |
| **`quantize_tiles` K=3** (4,608 tiles, `mcg`) | `87.25 ms` | **`40.22 ms`** | **2.17× faster** (`0` bit diffs) |
| **`quantize_tiles` K=4** (4,608 tiles, `mcg`) | `68.20 ms` | **`37.18 ms`** | **1.83× faster** (`0` bit diffs) |
| **End-to-end 2-layer MoE conversion** (`587B` experts, `--chunk 24`) | `1,348.4 s` | **`757.7 s`** | **1.78× faster** (`-5.65 GiB` peak VRAM) |
| **End-to-end 2-layer MoE conversion** (`587B` experts, `--chunk 32`) | `1,348.4 s` | **`661.7 s`** | **2.04× faster** (`2.35×` on `g2u2d4`) |
| **2-GPU concurrent determinism** (`suh`, `svh`, `trellis`) | RNG race | **`0` diffs** | **100% bit-identical** (1-GPU == 2-GPU) |

---

## What Changed

### 1. Bit-Exact `quantize_tiles` CUDA Kernel (`quantize_tiles_kernel.cuh`, `quantize.cu`, `quantize_tiles_instances.cuh`)
- **Bit-packed `temp_edges` (`uint8_t*`)**: Stores only the `K`-bit branch index `k` (`0 .. 2^K - 1`) instead of `uint16_t in_edge_idx`:
  - `K = 1, 2`: 2 bits/edge (4 edges/byte — **8× smaller**)
  - `K = 3, 4`: 4 bits/edge (2 edges/byte — **4× smaller**)
  - `K = 5..8`: 8 bits/edge (1 edge/byte — **2× smaller**)
  - Reconstructed in `backward()` via `prev_edge = (k << (16 - 2*K)) | (edge >> K)` and `encoded = (k << (16 - K)) | edge` (mathematically identical for all `K = 1..8`).
- **Branchless `half2` min + packed-`k` argmin**: Replaces scalar `__hlt` branches and `__halves2half2` repacks with `__hlt2_mask(err2, min_err2)` + bitwise `LOP3` select for both `min_err2` and packed `(min_k0 | (min_k1 << 16))` (preserving exact strict-`<` tie-breaking semantics).
- **4-wide (`2 × half2`) per thread**: All 4 consecutive `out_edge_idx` share `in_edge_idx = out_edge_idx >> K` for `K >= 2`, halving shared-memory `temp_costs_inc` loads, increasing ILP, and writing byte/`uint16_t`/`uint32_t`-aligned packed `temp_edges` with zero warp shuffles.
- **Skip dead pass-1 `temp_edges` writes**: `backward(128, false, ...)` stops at `ri == 0` and never reads `ri = 128..255` written during `i = 0..127` of `forward(128, -1)`. Skipping those writes cuts `temp_edges` global store traffic by **25%**.
- **Parallel `backward()` decode**: Thread 0 traces the 256-step pointer chain into aliased shared memory (`sh_encoded[256]`); threads `0..255` then run `decode_3inst<cb>()` and write outputs in parallel.
- **Occupancy & wave sizing (`sm_120`)**: `1024` threads/block for `K=2` (66.7% occupancy under 64.7 KB smem), `512` threads/block with `__launch_bounds__(512, 3)` for `K != 2` (100% occupancy on `sm_120`), and larger wave batch sizes (`4×SMs` for `K=2`, `6×SMs` for `K>=3`) enabled by 4×–8× smaller `temp_edges`.
- **Additional fixes**: Added missing `cb == 3` (`TrellisMX`) linear-step fast path in `i = 1..255`, 64-bit tile offsets for `temp_edges`, and `local_idx < 0` overflow guard in `argmin_cost()`.

### 2. Python Quantization Pipeline (`quantize.py`)
- **Multi-GPU thread safety & determinism**: Replaced the global `finalize_capture_H_mutex` with per-`H_data` locks and replaced global `torch.manual_seed()` with thread-local `torch.Generator(device=device)` so concurrent GPU worker threads never clobber each other's `su`/`sv` RNG draws.
- **Vectorized `block_ldl` and `blockwise_preapply_had_l_/r_`**: Replaced Python loops with single `torch.bmm` / batched matmul calls; removed redundant double `.cpu()` copy in `finalize_capture_H`.
- **Group by `id(H_data)` in `quantize_exl3_batch`**: Tensors sharing the same Hessian (e.g., `gate_proj + up_proj` per expert) are concatenated along `dim=1` under one `L`, halving `Ls` VRAM and `baddbmm` traffic and reusing `Hd` in `block_trace`.
- **`torch.empty_like`**: Replaced `torch.zeros_like` for `quantized_tiles`, `quantized_idx`, `temp_costs`, and `temp_edges`.

### 3. v1.1.0 Improvements (Faster *and* Higher Quality — see [`CHANGELOG.md`](CHANGELOG.md))
- **Upstream `argmin_cost()` off-by-1 bug fix**: Reads `temp_costs` (final step `i = 255`) instead of `temp_costs_inc` (`i = 254`), giving **-0.20% lower tile MSE & held-out `out_S` at `K=2`** at `0.00 ms` cost (compile with `-DEXL3_EXACT_UPSTREAM_ARGMIN_BUG` for strict bit-exact parity with unpatched upstream).
- **Post-LDLQ closed-form optimal `sv` rescaling** (`quant_args["post_ldlq_sv"] = True`): Folds the exact Hessian-optimal per-column scale into `sv` (~2 ms/expert, 0 extra bits, 100% standard EXL3), cutting `proxy_err` by **-0.53% to -0.68%**.
- **Warm-started `g_scale_search_batch`** (`quant_args["fast_g_scale"] = True`): **1.55×–1.59× faster** scale search with automatic full-grid fallback on boundary hits (**+11–13% end-to-end speedup** on top of v1).
- **Vectorized `block_trace`** (**2.4×–3.5× faster**) and **8-wide `quantize_tiles` for `K = 2, 3`** (**+2.5% faster**, `0` spills).

---

## PROOF (Verified Measurements)

All raw measurement records are committed under [`proof/`](proof/):
- [`proof/gate1_gate2_summary.json`](proof/gate1_gate2_summary.json)
- [`proof/gate3_e2e_2layer.json`](proof/gate3_e2e_2layer.json)
- [`proof/v2_spark5_research.json`](proof/v2_spark5_research.json)

**Test environment:** 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`, 188 SMs, 96 GB each), CUDA 13.3 (`nvcc V13.3.73`), PyTorch `2.14.1+cu130`.

### Gate 1: CUDA Kernel Bit-Exactness (`tests/verify_bit_exact.py`)
Tested against saved outputs from the unmodified baseline `exllamav3_ext`:
- **Scope:** All **32 `(K, cb)` instantiations** (`K = 1..8`, `cb = 0..3`), batch sizes `1, 17, 188, 189, 564, 4608`, plus `zeros`, `tied_const`, `tied_pattern`, `extreme (±10.0)`, and `±65000.0` overflow-safety tiles.
- **Result:** **`291 / 291` cases passed, `0` failures (`idx_diff == 0`, `max_w_diff == 0.0`).**

| Bitwidth (`cb=1 mcg`, 4,608 tiles) | Baseline | Optimized | Throughput | Speedup |
|---|---:|---:|---:|---:|
| `K=2` | `103.32 ms` | **`41.82 ms`** | `110,186 tiles/s` | **2.47×** |
| `K=3` | `87.25 ms` | **`40.22 ms`** | `114,557 tiles/s` | **2.17×** |
| `K=4` | `68.20 ms` | **`37.18 ms`** | `123,949 tiles/s` | **1.83×** |

### Gate 2: Multi-GPU Thread-Safety & Determinism (`tests/verify_multigpu_determinism.py`)
16 experts (`gate+up` at `K=3` sharing `H_data`, `down` at `K=4`, `H=1024, I=512`) quantized concurrently across 2 GPUs with `ThreadPoolExecutor(2)`:
- **2-GPU Run A vs Run B:** `tensor_diffs = 0`, `max_perr_diff = 0.00e+00` (bit-identical `suh`, `svh`, `trellis`).
- **1-GPU Opt vs 2-GPU Run A:** `tensor_diffs = 0`, `max_perr_diff = 0.00e+00`.
- **1-GPU Opt vs Baseline:** mean `proxy_err` `0.00570893` → `0.00570895` (`+1.53e-08` fp32 GEMM rounding noise).

### Gate 3: End-to-End 2-Layer Verification (587B-Expert MoE, Layers 0–1)
Full end-to-end conversion of Layers 0 (`g3u3d3`) and 1 (`g2u2d4`, fed by Layer 0's quantized activations) of a 48-layer × 384-expert MoE (`H=4608, I=2304`), 32 calibration rows (62,560 tokens), 16 sensitivity rows:

| Metric | Baseline (`--chunk 16`) | Optimized (`--chunk 24`) | Optimized (`--chunk 32`) |
|---|---:|---:|---:|
| **Layer 0 wall time** (`g3u3d3`) | `573.4 s` (`quant 545.5 s`) | **`380.1 s`** (`quant 349.9 s`) | **`332.2 s`** (`quant 308.9 s`) |
| **Layer 1 wall time** (`g2u2d4`) | `775.0 s` (`quant 745.8 s`) | **`377.6 s`** (`quant 353.0 s`) | **`329.5 s`** (`quant 312.0 s`) |
| **2-Layer total time** | `1,348.4 s` (22.5 min) | **`757.7 s`** (**1.78×**) | **`661.7 s`** (**2.04×**) |
| **Peak VRAM (GPU 0 / GPU 1)** | `89.62 / 68.59 GiB` | **`83.97 / 65.60 GiB`** | `87.25 / 73.98 GiB` |
| **L0 `shared_in_g`** | `0.9395274485824094` | **`0.9395274485824094`** (`0.0` diff) | **`0.9395274485824094`** |
| **L1 `shared_in_g`** | `0.9909716789505901` | **`0.9909716789505901`** (`0.0` diff) | **`0.9909716789505901`** |
| **L0 `S[g3u3d3]`** | `0.018969` | `0.018979` (`+1.05e-5`) | `0.018979` (`opt24` vs `opt32`: `+6.45e-9`) |
| **L1 `S[g2u2d4]`** | `0.018215` | `0.018229` (`+1.42e-5`) | `0.018231` |
| **L0 `proxy_err` mean** (`g/u/d`) | `0.003159 / 0.003358 / 0.005773` | `0.003159 / 0.003358 / 0.005773` | — |
| **L1 `proxy_err` mean** (`g/u/d`) | `0.010926 / 0.012198 / 0.001256` | `0.010926 / 0.012197 / 0.001256` | — |
| **Fallbacks / Safetensors** | `0` / 4,608 tensors/layer | **`0` / 4,608 tensors/layer** | **`0` / 4,608 tensors/layer** |

*(Note: the tiny `~1e-5` `S` delta vs baseline is from baseline's 2-GPU `torch.manual_seed` race on `down_proj`'s unforced `su` draws; `opt24` vs `opt32` agrees to `6.45e-9`.)*

---

## Installation (Drop-in or Patch)

### Option A: Apply the unified patch onto an `exllamav3` checkout
```bash
cd /path/to/exllamav3
git apply /path/to/exl3-fast-quant/patches/exl3_fast_quant.patch
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=$(nproc) python setup.py build_ext --inplace
# (Adjust TORCH_CUDA_ARCH_LIST for your GPU, e.g. "8.9" for Ada, "9.0" for Hopper, "12.0" for Blackwell)
```

### Option B: Copy the drop-in files directly
```bash
cp -r /path/to/exl3-fast-quant/exllamav3/* /path/to/exllamav3/exllamav3/
cd /path/to/exllamav3
MAX_JOBS=$(nproc) python setup.py build_ext --inplace
```

---

## Reproducing the Proof Yourself

```bash
# 1. Before patching (baseline exllamav3):
python tests/verify_bit_exact.py --mode save_ref --ref /tmp/ref_tiles.pt
python tests/verify_multigpu_determinism.py --mode save_base --ref /tmp/ref_gate2.pt

# 2. Apply patch & rebuild exllamav3_ext, then verify:
python tests/verify_bit_exact.py --mode verify --ref /tmp/ref_tiles.pt
python tests/verify_multigpu_determinism.py --mode verify --ref /tmp/ref_gate2.pt
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Built on top of [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3).

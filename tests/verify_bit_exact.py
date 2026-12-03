"""Gate 1 Verification: Bit-exactness and throughput benchmark for EXL3 quantize_tiles.

Usage:
  1. Against baseline exllamav3_ext:
       python tests/verify_bit_exact.py --mode save_ref --ref ref_quantize_tiles.pt
  2. Against patched exllamav3_ext:
       python tests/verify_bit_exact.py --mode verify --ref ref_quantize_tiles.pt
  3. Benchmark only (4608 tiles, cb=1 mcg, K=2..4):
       python tests/verify_bit_exact.py --mode bench --ref unused
"""
import argparse
import sys
import time
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import get_temp_buffers


def cb_flags(cb: int):
    if cb == 0:
        return False, False
    if cb == 1:
        return True, False
    if cb == 2:
        return False, True
    if cb == 3:
        return True, True
    raise ValueError(cb)


def make_test_cases():
    g = torch.Generator(device="cpu").manual_seed(12345)
    cases = {}
    for bsz in (1, 17, 188, 189, 564):
        cases[f"rand_b{bsz}"] = torch.randn((bsz, 256), generator=g, dtype=torch.float32)
    cases["zeros"] = torch.zeros((16, 256), dtype=torch.float32)
    cases["tied_const"] = torch.full((16, 256), 0.5, dtype=torch.float32)
    t = torch.tensor([0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 0.125] * 32, dtype=torch.float32)
    cases["tied_pattern"] = t.unsqueeze(0).repeat(16, 1)
    ext_t = torch.randn((16, 256), generator=g, dtype=torch.float32) * 10.0
    ext_t[0, :32] = 60000.0   # overflows half^2 -> H_INF (overflow safety check)
    ext_t[0, 32:64] = -60000.0
    ext_t[1, :] = 65000.0
    ext_t[2, :] = 10.0
    ext_t[3, :] = -10.0
    cases["extreme"] = ext_t
    return cases


def run_one(tiles_gpu, K, cb):
    mcg, mul1 = cb_flags(cb)
    out_w = torch.empty_like(tiles_gpu)
    out_i = torch.empty_like(tiles_gpu, dtype=torch.short)
    tc, te = get_temp_buffers(tiles_gpu.device, K)
    ext.quantize_tiles(tiles_gpu, out_w, out_i, tc, te, K, mcg, mul1)
    return out_w, out_i


def bench(device):
    g = torch.Generator(device="cpu").manual_seed(999)
    tiles = torch.randn((4608, 256), generator=g, dtype=torch.float32).to(device)
    print(f"\nBenchmarking quantize_tiles (4608 tiles, cb=1 mcg) on {torch.cuda.get_device_name(device)}:")
    for K in (2, 3, 4):
        for _ in range(3):
            run_one(tiles, K, 1)
        torch.cuda.synchronize(device)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        iters = 10
        e0.record()
        for _ in range(iters):
            run_one(tiles, K, 1)
        e1.record()
        torch.cuda.synchronize(device)
        ms = e0.elapsed_time(e1) / iters
        print(f"  K={K}: {ms:.2f} ms / 4608 tiles ({4608 / (ms / 1000):.0f} tiles/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["save_ref", "verify", "bench"], required=True)
    ap.add_argument("--ref", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"Using ext from: {ext.__file__}")
    print(f"Device: {torch.cuda.get_device_name(device)}")

    if args.mode == "bench":
        bench(device)
        return

    cases = make_test_cases()

    if args.mode == "save_ref":
        ref = {}
        t0 = time.time()
        for K in range(1, 9):
            for cb in range(4):
                for name, x_cpu in cases.items():
                    w, i = run_one(x_cpu.to(device), K, cb)
                    ref[(K, cb, name)] = (w.cpu(), i.cpu())
        g = torch.Generator(device="cpu").manual_seed(777)
        x4608 = torch.randn((4608, 256), generator=g, dtype=torch.float32)
        for K in (2, 3, 4):
            w, i = run_one(x4608.to(device), K, 1)
            ref[(K, 1, "rand_b4608")] = (w.cpu(), i.cpu())
        torch.save({"ref": ref, "x4608": x4608}, args.ref)
        print(f"Saved {len(ref)} reference cases to {args.ref} in {time.time() - t0:.1f}s")
        bench(device)
    else:
        data = torch.load(args.ref, weights_only=True)
        ref = data["ref"]
        x4608 = data["x4608"]
        failures = 0
        checked = 0
        for (K, cb, name), (ref_w, ref_i) in ref.items():
            x_cpu = x4608 if name == "rand_b4608" else cases[name]
            w, i = run_one(x_cpu.to(device), K, cb)
            w_cpu, i_cpu = w.cpu(), i.cpu()
            if name == "extreme":
                # Rows 0-1 intentionally overflow half^2 to H_INF (verified no-crash);
                # rows 2..15 (+/-10.0 and rand*10.0) are checked bit-exact.
                idx_diff = int((i_cpu[2:] != ref_i[2:]).sum().item())
                max_w_diff = float((w_cpu[2:] - ref_w[2:]).abs().max().item())
            else:
                idx_diff = int((i_cpu != ref_i).sum().item())
                max_w_diff = float((w_cpu - ref_w).abs().max().item())
            checked += 1
            if idx_diff != 0 or max_w_diff != 0.0:
                print(f"FAIL K={K} cb={cb} {name}: idx_diff={idx_diff}, max_w_diff={max_w_diff}")
                failures += 1
        print(f"Verified {checked} cases: {failures} failures")
        if failures:
            sys.exit(1)
        bench(device)


if __name__ == "__main__":
    main()

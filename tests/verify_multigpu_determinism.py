"""Gate 2 Verification: Multi-GPU thread-safety, determinism, and baseline parity for quantize_exl3_batch.

Usage:
  1. Against baseline exllamav3:
       python tests/verify_multigpu_determinism.py --mode save_base --ref ref_gate2.pt
  2. Against patched exllamav3 (requires 2 CUDA GPUs for 2-GPU determinism check):
       python tests/verify_multigpu_determinism.py --mode verify --ref ref_gate2.pt
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import torch

from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch
from exllamav3.ext import exllamav3_ext as ext


def make_problem(n_experts=16, H=1024, I=512):
    g = torch.Generator(device="cpu").manual_seed(42)
    gate = [torch.randn((H, I), generator=g, dtype=torch.float32) * 0.05 for _ in range(n_experts)]
    up = [torch.randn((H, I), generator=g, dtype=torch.float32) * 0.05 for _ in range(n_experts)]
    down = [torch.randn((I, H), generator=g, dtype=torch.float32) * 0.05 for _ in range(n_experts)]
    H_in, H_dn = [], []
    for _ in range(n_experts):
        a = torch.randn((H, H // 4), generator=g, dtype=torch.float32) * 0.1
        H_in.append(a @ a.T + 0.5 * torch.eye(H))
        b = torch.randn((I, I // 4), generator=g, dtype=torch.float32) * 0.1
        H_dn.append(b @ b.T + 0.5 * torch.eye(I))
    return gate, up, down, H_in, H_dn


def make_hd(Hm, key, dev):
    return {
        "H": Hm.clone().to(dev),
        "first_key": key,
        "count": 100,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def run_experts(gate, up, down, H_in, H_dn, devices, chunk=4, K_gu=3, K_dn=4):
    ne = len(gate)
    chunks = [list(range(c0, min(ne, c0 + chunk))) for c0 in range(0, ne, chunk)]
    lock = threading.Lock()
    it = iter(chunks)
    out = {}

    def take():
        with lock:
            return next(it, None)

    def worker(d):
        dev = torch.device(f"cuda:{d}")
        with torch.cuda.device(dev), torch.inference_mode():
            while (es := take()) is not None:
                hd_gu = {e: make_hd(H_in[e], f"e{e}.gu", dev) for e in es}
                hd_dn = {e: make_hd(H_dn[e], f"e{e}.dn", dev) for e in es}

                gu_ws, gu_hds, gu_qas, gu_meta = [], [], [], []
                for e in es:
                    for pj, src in (("gate", gate), ("up", up)):
                        gu_ws.append(src[e].to(dev).contiguous())
                        gu_hds.append(hd_gu[e])
                        gu_qas.append({"seed": 7 + e, "K": K_gu, "devices": [d], "device_ratios": None, "apply_out_scales": True, "mcg": True})
                        gu_meta.append((e, pj))
                res_gu = quantize_exl3_batch(gu_ws, gu_hds, gu_qas)
                for (e, pj), (perr, t) in zip(gu_meta, res_gu):
                    cpu_t = {k: v.cpu() for k, v in t.items()}
                    with lock:
                        out[(e, pj)] = (perr, cpu_t)

                dn_ws = [down[e].to(dev).contiguous() for e in es]
                dn_hds = [hd_dn[e] for e in es]
                dn_qas = [{"seed": 7 + e, "K": K_dn, "devices": [d], "device_ratios": None, "apply_out_scales": True, "mcg": True} for e in es]
                res_dn = quantize_exl3_batch(dn_ws, dn_hds, dn_qas)
                for e, (perr, t) in zip(es, res_dn):
                    cpu_t = {k: v.cpu() for k, v in t.items()}
                    with lock:
                        out[(e, "down")] = (perr, cpu_t)

    if len(devices) == 1:
        worker(devices[0])
    else:
        with ThreadPoolExecutor(len(devices)) as ex:
            for f in [ex.submit(worker, d) for d in devices]:
                f.result()
    return out


def compare_exact(a, b, label):
    assert set(a.keys()) == set(b.keys())
    max_perr_diff = 0.0
    tensor_diffs = 0
    for k in sorted(a.keys()):
        pa, ta = a[k]
        pb, tb = b[k]
        max_perr_diff = max(max_perr_diff, abs(pa - pb))
        for tk in ("suh", "svh", "trellis"):
            if not torch.equal(ta[tk], tb[tk]):
                tensor_diffs += 1
    print(f"[{label}] max_perr_diff={max_perr_diff:.2e}, tensor_diffs={tensor_diffs}")
    return max_perr_diff, tensor_diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["save_base", "verify"], required=True)
    ap.add_argument("--ref", required=True)
    args = ap.parse_args()

    print(f"Using ext from: {ext.__file__}")
    gate, up, down, H_in, H_dn = make_problem()

    if args.mode == "save_base":
        t0 = time.time()
        out = run_experts(gate, up, down, H_in, H_dn, devices=[0], chunk=4)
        torch.save(out, args.ref)
        print(f"Saved baseline 1-GPU output to {args.ref} in {time.time() - t0:.2f}s")
    else:
        base = torch.load(args.ref, weights_only=True)
        opt_1gpu = run_experts(gate, up, down, H_in, H_dn, devices=[0], chunk=4)
        p_base = [v[0] for v in base.values()]
        p_opt = [v[0] for v in opt_1gpu.values()]
        diffs = [opt_1gpu[k][0] - base[k][0] for k in base]
        mean_delta = sum(diffs) / len(diffs)
        print(f"[1-GPU opt vs baseline] mean proxy_err: base={sum(p_base)/len(p_base):.8f}, opt={sum(p_opt)/len(p_opt):.8f}, mean_delta={mean_delta:+.2e}")
        assert abs(mean_delta) <= 1e-6

        if torch.cuda.device_count() >= 2:
            opt_2a = run_experts(gate, up, down, H_in, H_dn, devices=[1, 0], chunk=4)
            opt_2b = run_experts(gate, up, down, H_in, H_dn, devices=[1, 0], chunk=4)
            max_p_ab, tdiffs_ab = compare_exact(opt_2a, opt_2b, "2-GPU run A vs run B")
            assert tdiffs_ab == 0 and max_p_ab == 0.0
            max_p_12, tdiffs_12 = compare_exact(opt_1gpu, opt_2a, "1-GPU vs 2-GPU run A")
            assert tdiffs_12 == 0 and max_p_12 == 0.0
        print("Gate 2 PASSED!")


if __name__ == "__main__":
    main()

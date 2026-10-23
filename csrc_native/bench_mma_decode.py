"""MMA decode prototype: correctness + timing against the MetaX vendor kernel."""
import argparse, importlib.util, json, os, statistics, time
from pathlib import Path
import torch
from local_paths import NATIVE_DIR


def load(name, so):
    spec = importlib.util.spec_from_file_location(name, os.path.join(str(NATIVE_DIR), so))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference(q, k, v, gq, scale):
    """fp32 GQA attention reference."""
    b, hq, d = q.shape
    s = k.shape[1]
    hkv = hq // gq
    kf = k.float().permute(0, 2, 1, 3).reshape(b, hkv, s, d)
    vf = v.float().permute(0, 2, 1, 3).reshape(b, hkv, s, d)
    qf = q.float().view(b, hkv, gq, d)
    scores = torch.einsum("bkgd,bksd->bkgs", qf, kf) * scale
    probs = scores.softmax(-1)
    out = torch.einsum("bkgs,bksd->bkgd", probs, vf)
    return out.reshape(b, hq, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--seqlens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--gq", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--stage", type=int, default=5)
    args = ap.parse_args()

    ext = load("mxmmadec", "mxmmadec.so")
    torch.manual_seed(20261023)
    payload = {"kind": "mma_decode_prototype", "device": torch.cuda.get_device_name(0),
               "settings": vars(args) | {"output": str(args.output)}, "cases": []}

    try:
        from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache
        have_vendor = True
    except Exception as exc:
        have_vendor = False
        print("vendor unavailable:", exc, flush=True)

    d = args.head_dim
    for gq in args.gq:
        hkv = args.kv_heads
        hq = hkv * gq
        scale = d ** -0.5
        for batch in args.batches:
            for seqlen in args.seqlens:
                q = (torch.randn(batch, hq, d, device="cuda", dtype=torch.float16) * 0.25)
                k = (torch.randn(batch, seqlen, hkv, d, device="cuda", dtype=torch.float16) * 0.25)
                v = (torch.randn_like(k))
                o = torch.zeros_like(q)
                stream = torch.cuda.current_stream().cuda_stream
                ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                           batch, seqlen, hq, hkv, d, gq, scale, args.stage, stream)
                torch.cuda.synchronize()
                ref = reference(q, k, v, gq, scale)
                err = (o.float() - ref).abs()
                rel = err.max().item() / max(ref.abs().max().item(), 1e-6)

                case = {"gq": gq, "batch": batch, "seqlen": seqlen, "kv_heads": hkv,
                        "q_heads": hq, "max_abs_err": err.max().item(),
                        "mean_abs_err": err.mean().item(), "rel_err": rel,
                        "all_finite": bool(torch.isfinite(o).all().item())}

                # timing: mma vs vendor
                def run_mma():
                    ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                               batch, seqlen, hq, hkv, d, gq, scale, args.stage, stream)
                arms = {"mma": run_mma}
                if have_vendor:
                    bt = torch.arange(batch, device="cuda", dtype=torch.int32).view(batch, 1)
                    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                    def run_vendor():
                        return flash_attn_with_kvcache(q=q.unsqueeze(1), k_cache=k, v_cache=v,
                                                       block_table=bt, cache_seqlens=sl,
                                                       softmax_scale=scale, causal=True)
                    arms["vendor"] = run_vendor
                    vout = run_vendor()
                    case["vendor_vs_ref_err"] = (vout.float().squeeze(1) - ref).abs().max().item()
                    case["mma_vs_vendor_err"] = (o.float() - vout.float().squeeze(1)).abs().max().item()
                for name, fn in arms.items():
                    for _ in range(3):
                        fn()
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(args.rounds):
                        s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
                        s0.record(); fn(); s1.record(); torch.cuda.synchronize()
                        samples.append(s0.elapsed_time(s1))
                    case[name + "_ms"] = statistics.median(samples)
                if "vendor_ms" in case and case["mma_ms"] > 0:
                    case["mma_over_vendor"] = case["mma_ms"] / case["vendor_ms"]
                print(json.dumps(case), flush=True)
                payload["cases"].append(case)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload["status"] = "ok"
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()

"""Fair three-way comparison on one paged KV cache: MMA prototype, M1 scalar
kernel and the MetaX vendor kernel.

All three read the same paged cache through the same block table, so the
numbers are directly comparable.
"""
import argparse, importlib.util, json, math, os, statistics, time
from pathlib import Path
import torch
from local_paths import NATIVE_DIR


def load(name, so):
    # the pybind module name has to match the shared object name
    spec = importlib.util.spec_from_file_location(
        so[:-3] if so.endswith(".so") else so, os.path.join(str(NATIVE_DIR), so))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--seqlens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--nparts", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--mma-so", default="mxmmadec.so")
    ap.add_argument("--splits", type=int, default=1)
    args = ap.parse_args()

    mma = load("mxmmadec", args.mma_so)
    m1 = load("mxmmain", "mxmmain.so")
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    d = args.head_dim
    payload = {"kind": "mma_vs_m1_vs_vendor", "device": torch.cuda.get_device_name(0),
               "settings": vars(args) | {"output": str(args.output)}, "cases": []}
    stream = torch.cuda.current_stream().cuda_stream

    for gq in args.gq:
        hkv = args.kv_heads
        hq = hkv * gq
        scale = d ** -0.5
        for batch in args.batches:
            for seqlen in args.seqlens:
                torch.manual_seed(20261023 + batch + seqlen)
                q = (torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25)
                page_count = batch * math.ceil(seqlen / args.page_size)
                k = torch.randn(page_count, args.page_size, hkv, d,
                                device="cuda", dtype=torch.float16) * 0.25
                v = torch.randn_like(k)
                bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
                bt = bt.reshape(batch, -1)
                sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                o = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)

                splits = max(1, args.splits)
                o_scratch = torch.zeros(splits, batch, hkv, gq, d, device="cuda", dtype=torch.float32)
                lse_scratch = torch.zeros(splits, batch, hkv, gq, 4, device="cuda", dtype=torch.float32)

                def run_mma():
                    mma.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                               batch, page_count * args.page_size, hq, hkv, d, gq, scale, 5,
                               bt.data_ptr(), sl.data_ptr(), args.page_size,
                               bt.stride(0), 0, splits,
                               o_scratch.data_ptr(), lse_scratch.data_ptr(), stream)
                    if splits > 1:
                        mma.combine(o_scratch.data_ptr(), lse_scratch.data_ptr(),
                                    o.data_ptr(), batch, hkv, gq, d, splits, stream)
                    return o

                def run_m1():
                    return m1.paged_decode_split(q, k, v, bt, sl, scale, stream,
                                                 args.nparts,
                                                 math.ceil(seqlen / args.nparts / 16) * 16)

                def run_vendor():
                    return flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=v, block_table=bt,
                        cache_seqlens=sl, softmax_scale=scale, causal=True)

                arms = {"mma": run_mma, "m1": run_m1, "vendor": run_vendor}
                out = {}
                quality = {}
                for name, fn in arms.items():
                    out[name] = fn()
                    torch.cuda.synchronize()
                ref = out["vendor"].float().squeeze(1)
                for name in arms:
                    got = out[name].float()
                    if got.dim() == 4:
                        got = got.squeeze(1)
                    quality[name] = {
                        "max_abs_err_vs_vendor": (got - ref).abs().max().item(),
                        "all_finite": bool(torch.isfinite(got).all().item()),
                    }
                samples = {name: [] for name in arms}
                for name, fn in arms.items():
                    for _ in range(3):
                        fn()
                torch.cuda.synchronize()
                for _ in range(args.rounds):
                    for name, fn in arms.items():
                        s0 = torch.cuda.Event(enable_timing=True)
                        s1 = torch.cuda.Event(enable_timing=True)
                        s0.record(); fn(); s1.record()
                        torch.cuda.synchronize()
                        samples[name].append(s0.elapsed_time(s1))
                case = {"gq": gq, "batch": batch, "seqlen": seqlen, "kv_heads": hkv,
                        "q_heads": hq, "page_size": args.page_size,
                        "nparts": args.nparts, "mma_splits": splits,
                        "quality": quality}
                for name in arms:
                    case[name + "_ms"] = statistics.median(samples[name])
                case["mma_over_vendor"] = case["mma_ms"] / case["vendor_ms"]
                case["m1_over_vendor"] = case["m1_ms"] / case["vendor_ms"]
                case["mma_over_m1"] = case["mma_ms"] / case["m1_ms"]
                print(json.dumps(case), flush=True)
                payload["cases"].append(case)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload["status"] = "ok"
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()

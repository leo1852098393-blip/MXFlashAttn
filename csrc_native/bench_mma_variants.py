"""Timing comparison of the MMA decode kernel variants."""
import argparse, importlib.util, json, os, statistics
import torch
from local_paths import NATIVE_DIR


def load(so):
    spec = importlib.util.spec_from_file_location(
        so[:-3] if so.endswith(".so") else so, os.path.join(str(NATIVE_DIR), so))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sos", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--gq", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--stages", type=int, nargs="+", default=[4, 5])
    ap.add_argument("--rounds", type=int, default=8)
    args = ap.parse_args()

    d = 128
    hkv = args.kv_heads
    hq = hkv * args.gq
    scale = d ** -0.5
    torch.manual_seed(20261023)
    q = torch.randn(args.batch, hq, d, device="cuda", dtype=torch.float16) * 0.25
    k = torch.randn(args.batch, args.seqlen, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    o = torch.zeros_like(q)
    stream = torch.cuda.current_stream().cuda_stream

    out = {}
    for so in args.sos:
        ext = load(so)
        for stage in args.stages:
            def run():
                ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                           args.batch, args.seqlen, hq, hkv, d, args.gq, scale, stage,
                              0, 0, 0, 0, stream)
            for _ in range(3):
                run()
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.rounds):
                s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
                s0.record(); run(); s1.record(); torch.cuda.synchronize()
                samples.append(s0.elapsed_time(s1))
            ms = statistics.median(samples)
            out.setdefault(so, {})[f"stage{stage}_ms"] = round(ms, 4)
            out[so][f"stage{stage}_us_per_tile"] = round(ms * 1000.0 / (args.seqlen / 16), 3)
            print("%-22s stage%d  %8.4f ms   %7.3f us/tile" % (so, stage, ms,
                  ms * 1000.0 / (args.seqlen / 16)), flush=True)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()

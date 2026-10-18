import torch

from benchmarks.prefill import run_prefill_benchmarks


def test_local_prefill_benchmark_records_correctness_and_environment():
    result = run_prefill_benchmarks(
        device=torch.device("cpu"),
        cases=[
            {
                "batch_size": 1,
                "query_len": 4,
                "kv_len": 4,
                "gqa_ratio": 2,
                "head_dim": 64,
                "dtype": "float32",
                "causal": True,
            }
        ],
        warmup=0,
        repeats=1,
        chunk_size=2,
    )
    assert result["kind"] == "mxflashattn_prefill_local_benchmark"
    assert result["notes"]
    assert len(result["rows"]) == 1
    row = result["rows"][0]
    assert row["correctness_pass"]
    assert row["error"]["finite"]
    assert row["prototype_latency"]["sample_count"] == 1

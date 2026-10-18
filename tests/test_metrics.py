import pytest

from mxflashattn.metrics import percentile, summarize_latency, summarize_streaming_records


def test_percentile_uses_interpolation():
    assert percentile([10, 20, 30, 40], 0.95) == pytest.approx(38.5)


def test_latency_summary_is_machine_readable():
    summary = summarize_latency([1.0, 2.0, 4.0, 8.0])
    assert summary.sample_count == 4
    assert summary.p50_ms == pytest.approx(3.0)
    assert summary.median_ms == pytest.approx(3.0)
    assert summary.as_dict()["p99_ms"] == pytest.approx(7.88)


def test_streaming_summary_keeps_missing_first_token_as_a_quality_signal():
    summary = summarize_streaming_records(
        [
            {
                "first_token_latency_ms": 10,
                "request_finish_latency_ms": 30,
                "tokens_per_second": 100,
                "finished": True,
            },
            {
                "first_token_latency_ms": None,
                "request_finish_latency_ms": 40,
                "tokens_per_second": 80,
                "finished": False,
            },
        ]
    )
    assert summary.request_count == 2
    assert summary.first_token_count == 1
    assert summary.finished_count == 1
    assert not summary.as_dict()["all_requests_have_first_token"]
    assert summary.ttft_ms.p50_ms == 10


@pytest.mark.parametrize("quantile", [-0.1, 1.1])
def test_percentile_rejects_invalid_quantile(quantile):
    with pytest.raises(ValueError, match="quantile"):
        percentile([1, 2], quantile)

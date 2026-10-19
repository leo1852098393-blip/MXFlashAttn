import json

from scripts.summarize_c500_m1_profile import summarize


def write_run(root, name, path, tps, events):
    label = "v7" if path == "v7" else "m1_um2"
    payload = {
        "path": path,
        "results": {
            label: [{
                "batch": 16,
                "wall_s": 1.0,
                "tokens_per_s": tps,
                "prompt_tokens_max": 2048,
                "dispatch_events": events,
            }]
        },
    }
    (root / name).write_text(json.dumps(payload), encoding="utf-8")


def test_summary_requires_verified_dispatch_and_keeps_profile_uncalibrated(tmp_path):
    write_run(tmp_path, "v7_b16_s2048_np16.json", "v7", 100.0, {"native_decode": 10})
    write_run(
        tmp_path, "m1_b16_s2048_np16.json", "m1", 110.0,
        {"m1_split_decode": 10},
    )
    result = summarize(tmp_path, minimum_gain_pct=5.0, head_dim=128, gqa_ratio=4)
    assert result["cases"][0]["candidate"] is True
    assert result["profile"]["calibrated"] is False
    assert result["profile"]["metadata"]["correctness_gate"] == "pending"


def test_summary_rejects_unverified_m1_even_when_faster(tmp_path):
    write_run(tmp_path, "v7_b16_s2048_np16.json", "v7", 100.0, {"native_decode": 10})
    write_run(tmp_path, "m1_b16_s2048_np16.json", "m1", 150.0, {"vendor_direct": 10})
    result = summarize(tmp_path, minimum_gain_pct=5.0, head_dim=128, gqa_ratio=4)
    assert result["cases"][0]["candidate"] is False
    assert result["cases"][0]["reason"] == "m1_dispatch_unverified"


def test_summary_keeps_only_best_np_for_each_profile_shape(tmp_path):
    write_run(tmp_path, "v7_b16_s2048_np8.json", "v7", 100.0, {"native_decode": 10})
    write_run(tmp_path, "m1_b16_s2048_np8.json", "m1", 106.0, {"m1_split_decode": 10})
    write_run(tmp_path, "v7_b16_s2048_np16.json", "v7", 100.0, {"native_decode": 10})
    write_run(tmp_path, "m1_b16_s2048_np16.json", "m1", 120.0, {"m1_split_decode": 10})
    result = summarize(tmp_path, minimum_gain_pct=5.0, head_dim=128, gqa_ratio=4)
    assert len(result["profile"]["points"]) == 1
    assert result["profile"]["metadata"]["np_by_point"] == {"b16_s2048": 16}

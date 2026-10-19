"""Compare fixed-path E2E evidence; never convert throughput into kernel profiles."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from statistics import median

MATCH_FIELDS = ("model", "prompt_tokens", "max_tokens", "max_model_len", "seed",
                "enable_prefix_caching", "environment", "measurement")
EXPECTED = {"vendor": "vendor_direct", "v7": "native_decode", "m1": "m1_split_decode"}


def validate(payload):
    try:
        return _validate(payload)
    except (AttributeError, TypeError, ValueError, KeyError, OverflowError):
        return "malformed_evidence"


def _validate(payload):
    if payload.get("kind") != "fixed_path_e2e" or payload.get("schema_version") != 2:
        return "legacy_or_unknown_schema"
    if any(k not in payload for k in MATCH_FIELDS):
        return "missing_configuration"
    rows = payload.get("runs", [])
    if len(rows) < 3:
        return "insufficient_repeats"
    expected = EXPECTED.get(payload.get("path"))
    for row in rows:
        if not expected or row.get("successful_dispatch_events", {}).get(expected, 0) <= 0:
            return "dispatch_unverified"
        if any(row.get("successful_dispatch_events", {}).get(k, 0) > 0
               for k in ("native_decode", "m1_split_decode") if k != expected):
            return "mixed_native_paths"
        value = row.get("tokens_per_s", 0)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            return "invalid_timing"
        wall = row.get("wall_s", 0)
        total = row.get("gen_tokens", 0)
        if (not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall <= 0
                or not isinstance(total, int) or total <= 0
                or not math.isclose(value, total / wall, rel_tol=1e-6)):
            return "invalid_timing"
        batch = row.get("batch", 0)
        tokens = row.get("output_token_ids", [])
        if batch <= 0 or len(tokens) != batch or any(len(t) != payload["max_tokens"] for t in tokens):
            return "incomplete_output"
        if total != sum(map(len, tokens)):
            return "incomplete_output"
        if row.get("prompt_tokens") != [payload["prompt_tokens"]] * batch or not row.get("prompt_hash"):
            return "invalid_prompt_evidence"
    if len({r.get("repeat") for r in rows}) != len(rows):
        return "duplicate_repeats"
    if any(r["batch"] != rows[0]["batch"] or r["prompt_hash"] != rows[0]["prompt_hash"]
           or r["output_token_ids"] != rows[0]["output_token_ids"] for r in rows[1:]):
        return "repeatability_failed"
    return None


def compare(reference, candidate, minimum_gain_pct):
    for label, payload in (("reference", reference), ("candidate", candidate)):
        error = validate(payload)
        if error:
            return {"candidate": False, "reason": f"{label}:{error}"}
    if any(reference[k] != candidate[k] for k in MATCH_FIELDS):
        return {"candidate": False, "reason": "configuration_mismatch"}
    ref, cand = reference["runs"][0], candidate["runs"][0]
    if ref["batch"] != cand["batch"] or ref["prompt_hash"] != cand["prompt_hash"]:
        return {"candidate": False, "reason": "prompt_mismatch"}
    equal = ref["output_token_ids"] == cand["output_token_ids"]
    ref_tps = median(r["tokens_per_s"] for r in reference["runs"])
    cand_tps = median(r["tokens_per_s"] for r in candidate["runs"])
    gain = (cand_tps / ref_tps - 1) * 100
    passed = equal and gain >= minimum_gain_pct
    return {"candidate": passed, "reason": "eligible_for_hardware_review" if passed else
            "token_mismatch" if not equal else "no_material_throughput_gain",
            "token_ids_equal": equal, "gain_pct": gain,
            "reference_median_tokens_per_s": ref_tps, "m1_median_tokens_per_s": cand_tps}


def summarize(directory: Path, *, minimum_gain_pct=5.0, head_dim=None, gqa_ratio=None):
    if not math.isfinite(minimum_gain_pct) or minimum_gain_pct < 0:
        raise ValueError("minimum_gain_pct must be finite and non-negative")
    inputs, ignored = [], []
    for file in sorted(directory.glob("*.json")):
        if file.name in ("manifest.json", "summary.json"):
            continue
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("kind") != "fixed_path_e2e":
                ignored.append({"file": file.name, "reason": "legacy_or_unknown_schema"})
                continue
            error = validate(payload)
            if error:
                ignored.append({"file": file.name, "reason": error})
                continue
            inputs.append((file.name, payload))
        except (ValueError, OSError) as exc:
            ignored.append({"file": file.name, "reason": str(exc)})
    cases = []
    for file, candidate in inputs:
        if candidate.get("path") != "m1":
            continue
        row = {"file": file, "np": candidate.get("launch", {}).get("np"), "comparisons": {}}
        for backend in ("vendor", "v7"):
            matches = [p for _, p in inputs if p.get("path") == backend
                       and all(p.get(k) == candidate.get(k) for k in MATCH_FIELDS)
                       and p.get("runs") and candidate.get("runs")
                       and p["runs"][0].get("batch") == candidate["runs"][0].get("batch")]
            row["comparisons"][backend] = (
                compare(matches[0], candidate, minimum_gain_pct) if len(matches) == 1
                else {"candidate": False, "reason": "missing_or_ambiguous_reference"})
        row["candidate"] = all(c["candidate"] for c in row["comparisons"].values())
        cases.append(row)
    return {"kind": "e2e_candidate_review", "calibrated": False, "cases": cases,
            "ignored": ignored, "minimum_gain_pct": minimum_gain_pct,
            "profile": {"schema_version": 1, "calibrated": False, "environment": {}, "points": []},
            "note": "E2E throughput includes prefill and scheduling; no kernel latency or fixed-KV profile inferred."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minimum-gain-pct", type=float, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory, minimum_gain_pct=args.minimum_gain_pct)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Reviewed {len(result['cases'])} M1 configurations")


if __name__ == "__main__":
    main()

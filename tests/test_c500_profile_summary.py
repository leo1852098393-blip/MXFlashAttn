import copy
import json
import pytest
from scripts.summarize_c500_m1_profile import compare, summarize


def evidence(path, tps=100):
    event = {'vendor': 'vendor_direct', 'v7': 'native_decode', 'm1': 'm1_split_decode'}[path]
    return dict(schema_version=2, kind='fixed_path_e2e', path=path, model='qwen',
                prompt_tokens=128, max_tokens=2, max_model_len=2048, seed=0,
                enable_prefix_caching=False, environment={'device': 'C500'}, measurement='e2e',
                launch={'np': '16'}, runs=[dict(batch=1, repeat=r, tokens_per_s=tps, gen_tokens=2, wall_s=2/tps,
                    prompt_tokens=[128], prompt_hash='abc', output_token_ids=[[10, 11]],
                    successful_dispatch_events={event: 3}) for r in range(3)])


def test_summary_requires_both_references_and_never_infers_kernel_profile(tmp_path):
    for path in ('vendor', 'v7', 'm1'):
        (tmp_path / f'{path}.json').write_text(json.dumps(evidence(path, 120 if path == 'm1' else 100)))
    result = summarize(tmp_path)
    assert result['cases'][0]['candidate']
    assert result['profile']['points'] == []
    assert result['profile']['calibrated'] is False


@pytest.mark.parametrize('mutation,reason', [
    ('dispatch', 'dispatch_unverified'), ('tokens', 'token_mismatch'),
    ('model', 'configuration_mismatch'), ('prompts', 'prompt_mismatch'),
    ('nan', 'invalid_timing'), ('repeats', 'insufficient_repeats'),
    ('unstable', 'repeatability_failed'), ('mixed', 'mixed_native_paths')])
def test_rejects_misleading_measurements(mutation, reason):
    candidate = evidence('m1', 150)
    if mutation == 'dispatch':
        for r in candidate['runs']:
            r['dispatch_events'] = {'m1_split_decode': 100}
            r['successful_dispatch_events'] = {}
    elif mutation == 'tokens':
        for r in candidate['runs']: r['output_token_ids'] = [[10, 12]]
    elif mutation == 'model': candidate['model'] = 'other'
    elif mutation == 'prompts':
        for r in candidate['runs']: r['prompt_hash'] = 'different'
    elif mutation == 'nan': candidate['runs'][0]['tokens_per_s'] = float('nan')
    elif mutation == 'repeats': candidate['runs'] = candidate['runs'][:1]
    elif mutation == 'unstable': candidate['runs'][1]['output_token_ids'] = [[3, 4]]
    elif mutation == 'mixed': candidate['runs'][0]['successful_dispatch_events']['native_decode'] = 1
    result = compare(evidence('v7'), candidate, 5)
    assert not result['candidate']
    assert reason in result['reason']


def test_missing_vendor_is_not_vendor_speedup(tmp_path):
    for path in ('v7', 'm1'):
        (tmp_path / f'{path}.json').write_text(json.dumps(evidence(path, 120 if path == 'm1' else 100)))
    result = summarize(tmp_path)
    assert not result['cases'][0]['candidate']
    assert result['cases'][0]['comparisons']['v7']['candidate']


def test_old_results_cannot_become_new_evidence(tmp_path):
    (tmp_path / 'old.json').write_text(json.dumps({'results': {'m1_um2': []}}))
    result = summarize(tmp_path)
    assert result['cases'] == []
    assert result['ignored'][0]['reason'] == 'legacy_or_unknown_schema'


@pytest.mark.parametrize("field,value", [
    ("wall_s", -1), ("wall_s", float("inf")), ("gen_tokens", 4),
    ("successful_dispatch_events", []), ("output_token_ids", None),
])
def test_malformed_or_inconsistent_evidence_is_rejected(tmp_path, field, value):
    payload = evidence("m1")
    payload["runs"][0][field] = value
    (tmp_path / "bad.json").write_text(json.dumps(payload), encoding="utf-8")
    result = summarize(tmp_path)
    assert not result["cases"]
    assert result["ignored"]

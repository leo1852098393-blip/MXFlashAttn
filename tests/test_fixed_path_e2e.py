import json
import os
import sys
import types

import pytest

from csrc_native import bench_e2e_fixed


class _FakeCuda:
    @staticmethod
    def synchronize():
        return None

    @staticmethod
    def get_device_name(_index):
        return "fake-c500"


class _FakeTorch:
    __version__ = "fake-torch"
    cuda = _FakeCuda()


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3, 4]


class _FakeOutput:
    def __init__(self, prompt_ids):
        self.prompt_token_ids = prompt_ids
        self.outputs = [types.SimpleNamespace(token_ids=[7, 8])]


def _install_fake_runtime(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("MXFA_M1_NP", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    dispatch_log = None
    observed_flags = []
    backend = types.ModuleType("integrations.vllm.backend")

    def clear_dispatch_events(truncate_log=True):
        nonlocal dispatch_log
        if truncate_log and dispatch_log:
            dispatch_log.write_text("", encoding="utf-8")

    def register():
        return {"registered": "true", "backend_name": "fake"}

    backend.clear_dispatch_events = clear_dispatch_events
    backend.register_vllm_v1_backend = register

    class FakeLLM:
        def __init__(self, **kwargs):
            observed_flags.append((os.environ["MXFA_NATIVE_DECODE"], os.environ["MXFA_M1_DECODE"], os.environ["MXFA_M1_UM"]))
            self.kwargs = kwargs
            self.tokenizer = _FakeTokenizer()

        def get_tokenizer(self):
            return self.tokenizer

        def generate(self, prompts, _sampling, use_tqdm=False):
            nonlocal dispatch_log
            observed_flags.append((os.environ["MXFA_NATIVE_DECODE"], os.environ["MXFA_M1_DECODE"], os.environ["MXFA_M1_UM"]))
            dispatch_log = bench_e2e_fixed.Path(
                os.environ["MXFLASHATTN_DISPATCH_LOG"]
            )
            path = "m1_split_decode" if os.environ["MXFA_M1_DECODE"] == "1" else "vendor_direct"
            with dispatch_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"path": path, "fallback": False}) + "\n")
            return [_FakeOutput(p["prompt_token_ids"]) for p in prompts]

    vllm = types.ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kwargs: kwargs
    vllm.__version__ = "fake-vllm"
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "integrations.vllm.backend", backend)
    import integrations.vllm
    monkeypatch.setattr(integrations.vllm, "backend", backend, raising=False)
    return observed_flags


@pytest.mark.parametrize(("path", "expected"), [
    ("vendor", "vendor_direct"),
    ("m1", "m1_split_decode"),
])
def test_fixed_harness_keeps_path_fixed_and_archives_exact_inputs(monkeypatch, tmp_path, path, expected):
    observed_flags = _install_fake_runtime(monkeypatch)
    output = tmp_path / f"{path}.json"
    assert bench_e2e_fixed.main([
        "--model", "fake-model", "--path", path, "--batches", "2",
        "--prompt-tokens", "8", "--max-tokens", "2", "--repeats", "2",
        "--max-model-len", "32", "--output", str(output),
    ]) == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["kind"] == "fixed_path_e2e"
    assert len(payload["runs"]) == 2
    assert all(row["prompt_tokens"] == [8, 8] for row in payload["runs"])
    assert all(row["successful_dispatch_events"] == {expected: 1} for row in payload["runs"])
    assert payload["launch"]["np"] is None
    expected_flags = ("1", "1", "2") if path == "m1" else ("0", "0", "2")
    assert observed_flags == [expected_flags] * 4  # construction, warmup, two repeats
    assert all(row["output_token_ids"] == [[7, 8], [7, 8]] for row in payload["runs"])


def test_dispatch_fallback_does_not_count_as_success(tmp_path):
    log = tmp_path / "dispatch.jsonl"
    log.write_text("\n".join(json.dumps(event) for event in [
        {"path": "m1_split_decode", "fallback": "true"},
        {"path": "vendor_direct", "fallback": "false"},
        {"path": "unknown"},
    ]), encoding="utf-8")
    counts, successful = bench_e2e_fixed.collect_events(log)
    assert counts["m1_split_decode"] == 1
    assert successful == {"vendor_direct": 1}


def test_fixed_harness_rejects_context_overflow_before_import(monkeypatch, tmp_path):
    def fail_import(*_args):
        raise AssertionError("runtime must not be imported")

    monkeypatch.setattr(bench_e2e_fixed, "configure", fail_import)
    with pytest.raises(SystemExit):
        bench_e2e_fixed.main([
            "--model", "fake-model", "--path", "vendor",
            "--prompt-tokens", "8", "--max-tokens", "4",
            "--max-model-len", "10", "--output", str(tmp_path / "bad.json"),
        ])

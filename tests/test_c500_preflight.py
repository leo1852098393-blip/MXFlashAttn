import json
import sys
import types

from scripts import c500_preflight as preflight


def test_runtime_probe_reports_direct_error(monkeypatch, tmp_path):
    class FakeFunction:
        def __call__(self, pointer):
            pointer._obj.value = -1
            return 100

    class FakeError:
        def __call__(self, code):
            assert code == 100
            return b"no MACA-capable device is detected"

    fake = types.SimpleNamespace(
        mcGetDeviceCount=FakeFunction(),
        mcGetErrorString=FakeError(),
    )
    monkeypatch.setattr(preflight.ctypes, "CDLL", lambda _path: fake)
    runtime = tmp_path / "libmcruntime.so"
    runtime.write_bytes(b"")
    monkeypatch.setenv("MACA_RUNTIME_LIB", str(runtime))
    result = preflight.probe_maca_runtime()
    assert result["available"] is False
    assert result["error_code"] == 100
    assert "no MACA" in result["error_string"]


def test_preflight_returns_nonzero_when_torch_has_no_device(monkeypatch, capsys):
    fake_torch = types.SimpleNamespace(
        __version__="test",
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            device_count=lambda: 0,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(preflight, "probe_mx_smi", lambda: {
        "available": True, "attached_c500": True,
    })
    monkeypatch.setattr(preflight, "probe_maca_runtime", lambda: {
        "available": False, "error_code": 100,
    })
    assert preflight.main() == 2
    output = json.loads(capsys.readouterr().out)
    assert output["maca_runtime"]["error_code"] == 100

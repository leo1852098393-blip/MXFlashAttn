"""Backend-selection reproduction for vLLM 0.17 + vLLM-metax, with no GPU.

Why this file exists
--------------------
``tests/test_vllm_bridge.py`` starts with ``pytest.importorskip("vllm")``.  On
any machine without a vLLM install - including every CPU-only CI box - the
whole vLLM integration surface is *skipped*.  The 2026-10-23 C500 run
therefore reached the GPU with an unverified registration path: the candidate
reported ``registered=true`` while ``MXFlashAttnImpl`` was never constructed
and the dispatch log stayed empty.

This module rebuilds the two pieces that decide the outcome, faithfully and
from their real upstream sources, so the selection logic can be tested with
no GPU, no vLLM install and no network.

Upstream references
-------------------
* vLLM v0.17.0 - ``vllm/v1/attention/backends/registry.py``
  ``register_backend`` writes a module-level ``_ATTN_OVERRIDES`` dict;
  ``get_path``/``get_class`` read it; ``get_class`` resolves the path with
  ``resolve_obj_by_qualname`` at call time.
* MetaX-MACA/vLLM-metax - ``vllm_metax/platform.py``
  ``register_attention_backends()`` re-points
  ``AttentionBackendEnum.FLASH_ATTN`` at MetaX's own backend, and
  ``MacaPlatformBase.get_attn_backend_cls()`` calls it *before* resolving.
  Neither ``MxsmlMacaPlatform`` nor ``NonMxsmlMacaPlatform`` overrides that
  selector.

The tests below assert behaviour, not implementation details: the resolved
implementation class must be ``MXFlashAttnImpl`` regardless of which path
MetaX and vLLM take to get there.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------
# Faithful stand-ins for the upstream modules that decide the outcome.
# --------------------------------------------------------------------------

_VENDOR_IMPL_NAME = "MacaFlashAttentionImpl"


def _resolve_obj_by_qualname(qualname: str) -> Any:
    """Mirror of ``vllm.utils.import_utils.resolve_obj_by_qualname``."""
    module_name, obj_name = qualname.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


def _build_registry_module() -> types.ModuleType:
    """Rebuild vLLM v0.17.0 ``vllm/v1/attention/backends/registry.py``."""
    mod = types.ModuleType("vllm.v1.attention.backends.registry")
    overrides: dict[Any, str] = {}

    class AttentionBackendEnum(Enum):
        FLASH_ATTN = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
        TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
        CUSTOM = None

        def get_path(self, include_classname: bool = True) -> str:
            path = overrides.get(self, self.value)
            if not path:
                raise ValueError(
                    f"Backend {self.name} must be registered before use. "
                    f"Use register_backend(Backend.{self.name}, 'your.module.YourClass')"
                )
            if not include_classname:
                path = path.rsplit(".", 1)[0]
            return path

        def get_class(self) -> type:
            return _resolve_obj_by_qualname(self.get_path())

        def is_overridden(self) -> bool:
            return self in overrides

        def clear_override(self) -> None:
            overrides.pop(self, None)

    def register_backend(backend, class_path=None, is_mamba=False):
        def decorator(cls):
            overrides[backend] = f"{cls.__module__}.{cls.__qualname__}"
            return cls

        if class_path is not None:
            overrides[backend] = class_path
            return lambda x: x
        return decorator

    mod.AttentionBackendEnum = AttentionBackendEnum
    mod.register_backend = register_backend
    mod._ATTN_OVERRIDES = overrides
    return mod


def _build_metax_modules(registry_mod, *, available: bool) -> dict[str, types.ModuleType]:
    """Rebuild the MetaX modules the plugin and the platform depend on."""
    made: dict[str, types.ModuleType] = {}

    def add(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        made[name] = mod
        return mod

    # --- upstream vLLM flash attention -----------------------------------
    upstream_fa = add("vllm.v1.attention.backends.flash_attn")

    class UpstreamFlashAttentionImpl:
        def do_kv_cache_update(self, *args, **kwargs):  # pragma: no cover
            return None

    class UpstreamFlashAttentionBackend:
        @staticmethod
        def get_impl_cls():
            return UpstreamFlashAttentionImpl

    upstream_fa.FlashAttentionImpl = UpstreamFlashAttentionImpl
    upstream_fa.FlashAttentionBackend = UpstreamFlashAttentionBackend
    upstream_fa.get_flash_attn_version = lambda **kwargs: 3
    upstream_fa.flash_attn_varlen_func = lambda *a, **k: None
    upstream_fa.flash_attn_with_kvcache = lambda *a, **k: None
    upstream_fa.reshape_and_cache_flash = lambda *a, **k: None

    # --- MetaX vendor flash attention ------------------------------------
    metax_fa = add("vllm_metax.v1.attention.backends.flash_attn")

    class VendorFlashAttentionImpl:
        def do_kv_cache_update(self, *args, **kwargs):  # pragma: no cover
            return None

    class MacaFlashAttentionBackend:
        @staticmethod
        def get_impl_cls():
            return VendorFlashAttentionImpl

    metax_fa.FlashAttentionImpl = VendorFlashAttentionImpl
    metax_fa.MacaFlashAttentionBackend = MacaFlashAttentionBackend
    metax_fa.VendorFlashAttentionImpl = VendorFlashAttentionImpl

    # --- MetaX fa_utils ---------------------------------------------------
    fa_utils = add("vllm_metax.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: 3
    fa_utils.reshape_and_cache_flash = lambda *a, **k: None
    fa_utils.flash_attn_varlen_func = lambda *a, **k: None
    fa_utils.flash_attn_with_kvcache = lambda *a, **k: None

    # --- MetaX platform ---------------------------------------------------
    platform = add("vllm_metax.platform")
    AttentionBackendEnum = registry_mod.AttentionBackendEnum
    register_backend = registry_mod.register_backend

    def register_attention_backends() -> None:
        # Mirrors vllm_metax/platform.py:123-126 - re-points FLASH_ATTN at the
        # MetaX backend on every call.
        register_backend(
            AttentionBackendEnum.FLASH_ATTN,
            class_path="vllm_metax.v1.attention.backends.flash_attn.MacaFlashAttentionBackend",
        )

    class MacaPlatformBase:
        @classmethod
        def get_attn_backend_cls(
            cls,
            selected_backend,
            attn_selector_config,
            num_heads: int | None = None,
        ) -> str:
            # Mirrors vllm_metax/platform.py:469-500.
            register_attention_backends()
            if selected_backend is not None:
                return selected_backend.get_path()
            return AttentionBackendEnum.FLASH_ATTN.get_path()

    class MxsmlMacaPlatform(MacaPlatformBase):
        pass

    class NonMxsmlMacaPlatform(MacaPlatformBase):
        pass

    platform.register_attention_backends = register_attention_backends
    platform.MacaPlatformBase = MacaPlatformBase
    platform.MxsmlMacaPlatform = MxsmlMacaPlatform
    platform.NonMxsmlMacaPlatform = NonMxsmlMacaPlatform

    if not available:
        # Model an environment where the MetaX distribution cannot be imported
        # (missing wheel, wrong interpreter, C500 runtime not initialised).
        raise ImportError("vllm_metax is not importable in this environment")

    return made


def _install_fakes(*, metax_available: bool = True):
    """Install the fake modules and return (registry_mod, metax_modules)."""
    registry_mod = _build_registry_module()
    metax_mods = _build_metax_modules(registry_mod, available=metax_available)

    created = {
        "vllm": types.ModuleType("vllm"),
        "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.import_utils": types.ModuleType("vllm.utils.import_utils"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.ModuleType("vllm.v1.attention.backend"),
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm_metax": types.ModuleType("vllm_metax"),
        "vllm_metax.v1": types.ModuleType("vllm_metax.v1"),
        "vllm_metax.v1.attention": types.ModuleType("vllm_metax.v1.attention"),
        "vllm_metax.v1.attention.backends": types.ModuleType("vllm_metax.v1.attention.backends"),
    }
    created["vllm.utils.import_utils"].resolve_obj_by_qualname = _resolve_obj_by_qualname
    created["vllm.v1.attention.backend"].AttentionType = type("AttentionType", (), {"DECODE": "decode", "PREFILL": "prefill"})
    created["vllm.v1.attention.backends.registry"] = registry_mod
    created.update(metax_mods)

    saved = {name: sys.modules.get(name) for name in created}
    sys.modules.update(created)
    return registry_mod, metax_mods, saved


def _restore(saved: dict[str, Any]) -> None:
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def _reload_project_modules():
    """Drop the project's vLLM modules so they re-import against the fakes."""
    for name in [
        "integrations.vllm.backend",
        "integrations.vllm.vllm_plugin",
        "integrations.vllm.decoder_adapter",
    ]:
        sys.modules.pop(name, None)
    backend = importlib.import_module("integrations.vllm.backend")
    plugin = importlib.import_module("integrations.vllm.vllm_plugin")
    return backend, plugin


@pytest.fixture()
def vllm_fakes():
    registry_mod, metax_mods, saved = _install_fakes(metax_available=True)
    try:
        yield registry_mod, metax_mods
    finally:
        _restore(saved)
        for name in [
            "integrations.vllm.backend",
            "integrations.vllm.vllm_plugin",
            "integrations.vllm.decoder_adapter",
        ]:
            sys.modules.pop(name, None)


def _resolve_impl(registry_mod, selected_backend):
    """Run the MetaX selector exactly as vLLM would, then resolve the impl."""
    platform = sys.modules["vllm_metax.platform"]
    path = platform.MacaPlatformBase.get_attn_backend_cls(
        selected_backend, None, None
    )
    backend_cls = _resolve_obj_by_qualname(path)
    return backend_cls, backend_cls.get_impl_cls()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_selected_flash_attn_resolves_to_our_impl(vllm_fakes):
    """``--attention-backend FLASH_ATTN`` must land on MXFlashAttnImpl."""
    registry_mod, _ = vllm_fakes
    backend_mod, plugin = _reload_project_modules()

    backend_mod.register_vllm_v1_backend()

    _backend_cls, impl_cls = _resolve_impl(
        registry_mod, registry_mod.AttentionBackendEnum.FLASH_ATTN
    )
    assert impl_cls is plugin.MXFlashAttnImpl


def test_auto_selected_backend_resolves_to_our_impl(vllm_fakes):
    """The auto-select path (selected_backend=None) must also land on ours."""
    registry_mod, _ = vllm_fakes
    backend_mod, plugin = _reload_project_modules()

    backend_mod.register_vllm_v1_backend()

    _backend_cls, impl_cls = _resolve_impl(registry_mod, None)
    assert impl_cls is plugin.MXFlashAttnImpl


def test_survives_metax_reregistration(vllm_fakes):
    """MetaX re-registers FLASH_ATTN inside the selector; we must still win.

    ``register_attention_backends()`` runs *before* the backend is resolved.
    The project wraps that hook so it re-applies our class-path override
    afterwards, so the override has to survive the re-registration.
    """
    registry_mod, _ = vllm_fakes
    backend_mod, plugin = _reload_project_modules()

    backend_mod.register_vllm_v1_backend()

    platform = sys.modules["vllm_metax.platform"]
    platform.register_attention_backends()

    resolved_path = registry_mod.AttentionBackendEnum.FLASH_ATTN.get_path()
    assert resolved_path == "integrations.vllm.vllm_plugin.MXFlashAttnBackend"

    _backend_cls, impl_cls = _resolve_impl(registry_mod, None)
    assert impl_cls is plugin.MXFlashAttnImpl


def test_impl_patch_alone_survives_class_path_loss(vllm_fakes):
    """The ``get_impl_cls`` patch must carry the result on its own.

    This is the load-bearing path.  If the wrapper around
    ``register_attention_backends`` fails to install (wrong import order,
    ``vllm_metax`` not importable yet, a subclass overriding the hook), the
    class-path override is lost and MetaX's backend is resolved.  The patched
    ``MacaFlashAttentionBackend.get_impl_cls`` is then the only thing that can
    still hand vLLM our implementation.
    """
    registry_mod, _ = vllm_fakes
    backend_mod, plugin = _reload_project_modules()

    backend_mod.register_vllm_v1_backend()

    # Simulate MetaX winning the class-path race outright.
    registry_mod.register_backend(
        registry_mod.AttentionBackendEnum.FLASH_ATTN,
        class_path="vllm_metax.v1.attention.backends.flash_attn.MacaFlashAttentionBackend",
    )
    assert registry_mod.AttentionBackendEnum.FLASH_ATTN.get_path().endswith(
        "MacaFlashAttentionBackend"
    )

    _backend_cls, impl_cls = _resolve_impl(registry_mod, None)
    assert impl_cls is plugin.MXFlashAttnImpl


def test_worker_without_our_registration_falls_back_to_vendor(vllm_fakes):
    """A worker that never ran our registration gets the vendor backend.

    This documents why a parent-process registration is not enough: the
    plugin must be loaded inside every process that resolves the backend.
    """
    registry_mod, _ = vllm_fakes
    _reload_project_modules()

    _backend_cls, impl_cls = _resolve_impl(registry_mod, None)
    assert impl_cls is not None
    assert impl_cls.__name__ != "MXFlashAttnImpl"


def test_registration_failure_must_be_reported():
    """A failed MetaX patch must not be reported as a successful registration.

    This is the defect that made the 2026-10-23 C500 run report
    ``registered=true`` while the EngineCore worker kept the vendor
    backend: the MetaX compatibility layer was wrapped in
    ``except Exception: pass``.
    """
    registry_mod, metax_mods, saved = _install_fakes(metax_available=True)
    try:
        backend_mod, _plugin = _reload_project_modules()

        # Make the MetaX modules unimportable the way a missing or broken
        # vendor distribution does.  ``None`` in sys.modules makes the import
        # statement raise, exactly like a missing module.
        saved_meta = {
            name: sys.modules.get(name)
            for name in [
                "vllm_metax.platform",
                "vllm_metax.v1.attention.backends.flash_attn",
            ]
        }
        for name in saved_meta:
            sys.modules[name] = None
        try:
            result = backend_mod.register_vllm_v1_backend()
        finally:
            for name, module in saved_meta.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        assert result.get("registered") == "false", (
            "registration must report failure when the MetaX compatibility "
            f"layer could not be installed: {result}"
        )
        assert "steps" in result
        assert "metax_impl_patch" in result["steps"]
    finally:
        _restore(saved)
        for name in [
            "integrations.vllm.backend",
            "integrations.vllm.vllm_plugin",
            "integrations.vllm.decoder_adapter",
        ]:
            sys.modules.pop(name, None)


def test_registration_reports_a_successful_run(vllm_fakes):
    """A working registration must report the resolved implementation class."""
    registry_mod, _ = vllm_fakes
    backend_mod, plugin = _reload_project_modules()

    result = backend_mod.register_vllm_v1_backend()

    assert result.get("registered") == "true", result
    assert result.get("resolved_impl") == plugin.MXFlashAttnImpl.__qualname__
    assert all(value == "ok" for value in json.loads(result["steps"]).values())


def test_registry_override_is_visible_after_registration(vllm_fakes):
    """The class-path override must be observable in the registry itself."""
    registry_mod, _ = vllm_fakes
    backend_mod, _plugin = _reload_project_modules()

    backend_mod.register_vllm_v1_backend()

    assert registry_mod.AttentionBackendEnum.FLASH_ATTN.is_overridden()
    assert registry_mod.AttentionBackendEnum.FLASH_ATTN.get_path() == (
        "integrations.vllm.vllm_plugin.MXFlashAttnBackend"
    )


# --------------------------------------------------------------------------
# sitecustomize delivery
# --------------------------------------------------------------------------


def _run_python(cwd, env_extra=None, code="import sys; print('sitecustomize' in sys.modules)"):
    import os
    import subprocess

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    # The answer is the last line the child prints.  A child that starts with
    # the repository root on PYTHONPATH imports sitecustomize at interpreter
    # start-up, and that imports the vLLM platform plugin, which logs to the
    # same stream.  The logs come before the answer, never after it.
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def test_sitecustomize_only_loads_when_root_is_on_sys_path(tmp_path):
    """``sitecustomize.py`` is the project's per-process registration hook.

    CPython imports ``sitecustomize`` during interpreter start-up, but only
    if the module is *findable* on ``sys.path`` at that moment.  A vLLM v1
    EngineCore worker is spawned as a fresh process whose ``sys.path[0]`` is
    the script directory, not the repository root - so unless the repository
    root is exported through ``PYTHONPATH`` (or the process is started with
    the repository as its working directory), the hook never runs in the
    worker and the backend resolves to the vendor implementation.

    This test pins that mechanism down locally, with no GPU and no vLLM.
    """
    import os
    import subprocess

    root = REPO_ROOT
    assert (root / "sitecustomize.py").is_file(), "the project hook is missing"

    # A worker started outside the repository, with no PYTHONPATH.
    without = _run_python(cwd=tmp_path)
    assert without == "False", (
        "expected sitecustomize to be absent when the repository root is not "
        f"on sys.path, got {without!r}"
    )

    # A worker started with the repository root on PYTHONPATH.
    with_path = _run_python(
        cwd=tmp_path,
        env_extra={"PYTHONPATH": str(root)},
    )
    assert with_path == "True", (
        "expected sitecustomize to be imported when the repository root is "
        f"on PYTHONPATH, got {with_path!r}"
    )


def test_repository_root_is_not_on_sys_path_by_default(tmp_path):
    """A spawned worker inherits neither the cwd nor the repo root.

    ``python -c`` puts the *current directory* on ``sys.path``; a worker
    launched from anywhere else does not get the repository root, which is
    exactly why ``sitecustomize`` - and therefore the registration - can be
    missing in the process that actually resolves the backend.
    """
    import os
    import subprocess

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["MXFA_TEST_ROOT"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, os; print(os.environ.get('MXFA_TEST_ROOT','') in sys.path)"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


# --------------------------------------------------------------------------
# Worker-side delivery of the registration
# --------------------------------------------------------------------------


def _launcher_scripts():
    """Scripts under scripts/ that actually start a vLLM engine."""
    starters = []
    for script in sorted((REPO_ROOT / "scripts").glob("*.py")):
        text = script.read_text(encoding="utf-8", errors="replace")
        if "from vllm import" in text or "AsyncLLM" in text or "LLM(" in text:
            starters.append(script)
    return starters


def test_c500_launchers_export_pythonpath():
    """A launcher must put the repository root on PYTHONPATH, not sys.path."""
    offenders = []
    for script in _launcher_scripts():
        text = script.read_text(encoding="utf-8", errors="replace")
        if "PYTHONPATH" not in text:
            offenders.append(script.name)
    assert not offenders, (
        "these launchers start vLLM without exporting PYTHONPATH, so the "
        f"worker-side sitecustomize hook cannot fire: {sorted(offenders)}"
    )


def test_project_declares_a_general_plugins_entry_point():
    """The plugin must be delivered through vLLM's plugin entry point.

    vLLM loads the ``vllm.general_plugins`` group in every process it
    creates, including the spawned EngineCore worker that resolves the
    attention backend.  MetaX's own platform plugin is delivered that way,
    which is why it is present in the worker while a sitecustomize-only
    hook is not.
    """
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "vllm.general_plugins" in pyproject, (
        "no vllm.general_plugins entry point is declared; the plugin will "
        "not be loaded in spawned workers"
    )
    assert "integrations.vllm.plugin:register" in pyproject


def test_plugin_entry_point_is_callable_and_reentrant():
    """``integrations.vllm.plugin.register`` must be safe to call repeatedly."""
    module = importlib.import_module("integrations.vllm.plugin")
    assert callable(module.register)

    # Without vLLM installed the hook must not raise into the loader.
    module.register()
    module.register()


def test_plugin_entry_point_can_be_disabled(monkeypatch):
    """The opt-out switches must keep a baseline run on the vendor path."""
    module = importlib.import_module("integrations.vllm.plugin")
    monkeypatch.setenv("MXFLASHATTN_DISABLE_AUTOREGISTER", "1")
    monkeypatch.setenv("MXFLASHATTN_AUTOREGISTER", "1")
    called = []
    monkeypatch.setattr(
        "integrations.vllm.backend.register_vllm_v1_backend",
        lambda: called.append(1) or {"registered": "true"},
    )
    module.register()
    assert not called, "the hook must honour MXFLASHATTN_DISABLE_AUTOREGISTER"

    monkeypatch.delenv("MXFLASHATTN_DISABLE_AUTOREGISTER")
    monkeypatch.setenv("MXFLASHATTN_AUTOREGISTER", "0")
    module.register()
    assert not called, "the hook must honour MXFLASHATTN_AUTOREGISTER=0"

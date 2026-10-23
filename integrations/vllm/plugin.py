"""vLLM general-plugin hook for MXFlashAttn.

Why this file exists
--------------------
vLLM resolves the attention backend inside the **EngineCore worker**, which
is a separate process from the one that launched the server.  On 2026-10-23
the C500 run registered the backend in the parent only, so the worker kept
using the MetaX vendor implementation and the dispatch log stayed empty
while the harness still reported ``registered=true``.

Two mechanisms reach the worker:

* ``vllm.general_plugins`` - vLLM loads this entry-point group in every
  process it creates, including the worker.  This is the supported
  mechanism, and it is the same one MetaX's own platform plugin uses.
* ``sitecustomize.py`` - works only when the repository root is on
  ``PYTHONPATH`` at interpreter start-up, because CPython resolves
  ``sitecustomize`` during the ``site`` initialisation phase.  It is kept as
  a fallback for environments where the package is not installed.

The hook must be re-entrant: vLLM may call it several times, in several
processes, and it must never raise into the loader.
"""

from __future__ import annotations

import os
import sys


def _log(message: str) -> None:
    """Best-effort diagnostic; never raise from the plugin hook."""
    path = os.getenv("MXFLASHATTN_REGISTRATION_LOG")
    if path:
        try:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(f"pid={os.getpid()} {message}\n")
        except OSError:
            pass


def register() -> None:
    """Install the MXFlashAttn attention backend (re-entrant, non-raising).

    Enabled by default so that an installed package works without extra
    environment variables.  Two switches turn it off:

    * ``MXFLASHATTN_DISABLE_AUTOREGISTER=1`` - never register.  The baseline
      harness uses this so that a "vendor baseline" run really is the vendor
      path.
    * ``MXFLASHATTN_AUTOREGISTER=0`` - explicit opt-out for the same reason.
    """
    if os.getenv("MXFLASHATTN_DISABLE_AUTOREGISTER") == "1":
        return
    if os.getenv("MXFLASHATTN_AUTOREGISTER") == "0":
        return
    try:
        from integrations.vllm.backend import register_vllm_v1_backend
    except Exception as exc:  # pragma: no cover - depends on the environment
        _log(f"plugin import failed: {type(exc).__name__}: {exc}")
        return
    try:
        result = register_vllm_v1_backend()
    except Exception as exc:  # pragma: no cover - depends on the environment
        _log(f"plugin registration raised: {type(exc).__name__}: {exc}")
        return
    _log(f"plugin registration -> {result}")
    if result.get("registered") != "true":
        _log("plugin registration did NOT complete; the worker may fall back "
             "to the vendor backend")


__all__ = ["register"]

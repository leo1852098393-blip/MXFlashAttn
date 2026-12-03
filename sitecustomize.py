"""Worker-side vLLM registration for the local candidate run.

Python imports ``sitecustomize`` by itself whenever the repository root is on
``sys.path``, which is what the remote harnesses arrange with ``PYTHONPATH``.
This hook therefore registers the MXFlashAttn backend in every process that
starts that way, and it uses the same two switches as the plugin entry point
in ``integrations/vllm/plugin.py``:

* ``MXFLASHATTN_DISABLE_AUTOREGISTER=1`` - never register;
* ``MXFLASHATTN_AUTOREGISTER=0`` - explicit opt-out.

One switch governs both paths, so a baseline run that sets either of them
really is the vendor path.  A clone of this repository that does not want the
hook sets one of them; nothing else about the tree changes.
"""

import os

if os.getenv("MXFLASHATTN_DISABLE_AUTOREGISTER") != "1" and (
    os.getenv("MXFLASHATTN_AUTOREGISTER", "1") != "0"
):
    try:
        from integrations.vllm.backend import register_vllm_v1_backend

        register_vllm_v1_backend()
    except Exception as exc:  # pragma: no cover - only exercised in vLLM workers
        path = os.getenv("MXFLASHATTN_REGISTRATION_ERROR_LOG")
        if path:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(f"{type(exc).__name__}: {exc}\n")

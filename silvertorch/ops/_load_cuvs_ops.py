# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Loads the optional cuVS extension (silvertorch._C_cuvs), which registers
torch.ops.st.cagra_two_hop_search and torch.ops.st.cagra_build.

The extension exists only when silvertorch was built with SILVERTORCH_CUVS_PREFIX
set. Importing this module never raises: check HAS_CUVS, or call require_cuvs().

Three states: loaded (HAS_CUVS True, LOAD_ERROR None), not built (False, None),
and built but not loadable (False, LOAD_ERROR holds the import error).
"""

import importlib

import silvertorch.ops._load_ops  # noqa: F401  (imports torch, registers the default ops)

HAS_CUVS = False
LOAD_ERROR = None
try:
    importlib.import_module("silvertorch._C_cuvs")
    HAS_CUVS = True
except ModuleNotFoundError as e:
    if e.name != "silvertorch._C_cuvs":
        LOAD_ERROR = f"silvertorch._C_cuvs failed to load: {e}"
except ImportError as e:  # built, but libcuvs or a dependency did not load
    LOAD_ERROR = f"silvertorch._C_cuvs failed to load: {e}"


def require_cuvs() -> None:
    if HAS_CUVS:
        return
    if LOAD_ERROR is not None:
        # Built, but broken: not the same as "not built".
        raise RuntimeError(
            "the cuVS extension was built but cannot be used: " + LOAD_ERROR
        )
    raise RuntimeError(
        "silvertorch was built without the cuVS extension (set SILVERTORCH_CUVS_PREFIX "
        "and rebuild)"
    )

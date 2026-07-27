"""Vendored Xtrapolation (Pfister & Buhlmann, to appear JMLR; arXiv:2402.09758).

Upstream is not a PyPI package, so the two library files are vendored verbatim except for one
change: ``import jax`` is made lazy (see VENDORED.md). Upstream commit SHA is in VENDORED.md.

Packaging note (not a source edit): upstream's own ``xtrapolation.py`` does
``from xtrapolation.helpers import ...``, assuming ``xtrapolation`` is importable as a top-level
package (true in the original repo layout; not true once vendored under ``third_party/``). Rather
than edit the vendored file, this package aliases itself under the top-level name
``xtrapolation`` in ``sys.modules`` before importing the submodule below, so that self-import
resolves to these same vendored files with zero changes to their content. The assert immediately
below guards that alias: today no top-level ``xtrapolation`` module can already exist, but if one
ever did, ``setdefault`` would silently keep it and the vendored self-import would bind to
foreign code instead of these files.
"""

import sys
import warnings

sys.modules.setdefault('xtrapolation', sys.modules[__name__])
assert sys.modules['xtrapolation'] is sys.modules[__name__], (
    "a foreign top-level 'xtrapolation' module already existed; the vendored self-import "
    "would silently bind to it instead of these files"
)

# Suppress only the two Pydantic-2.0-deprecation warnings from the vendored `class Config:`
# pattern in helpers.py (DerivativeConfig/ExtrapolationConfig). Scoped to this import so it
# cannot hide an unrelated warning elsewhere; the vendored source is intentionally left untouched.
with warnings.catch_warnings():
    from pydantic import PydanticDeprecatedSince20

    warnings.simplefilter('ignore', PydanticDeprecatedSince20)

    from third_party.xtrapolation.xtrapolation import (  # noqa: F401,E402
        DerivativeConfig,
        ExtrapolationConfig,
        Xtrapolation,
    )

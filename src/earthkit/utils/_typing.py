# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Type aliases shared across earthkit-utils.

This module must not import anything from earthkit, so that every other module can import it.
"""

from __future__ import annotations

from typing import Any, TypeAlias

# TODO: replace these aliases with real types (e.g. an Array API protocol) in the future. They
# are Any for now because no type covers the arrays of every supported backend (numpy, cupy,
# torch, jax, ...), so they document intent but are not checked by mypy.

# An array object from any supported array backend.
Array: TypeAlias = Any

# An Array, or an object that can be converted to one (e.g. a scalar or a nested sequence).
ArrayLike: TypeAlias = Any

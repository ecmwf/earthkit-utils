# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from earthkit.utils.units.convert import (
    UnitLike,
    UnitSpec,
    are_compatible,
    are_equal,
    convert,
    convert_array,
    convert_dataarray,
    convert_dataset,
    convert_units,
)
from earthkit.utils.units.units import PintUnits, StrUnits, Units

# TODO: remove the deprecated convert_units, convert_array, convert_dataarray and
# convert_dataset once earthkit-data and earthkit-plots use convert.

__all__ = [
    "PintUnits",
    "StrUnits",
    "UnitLike",
    "UnitSpec",
    "Units",
    "are_compatible",
    "are_equal",
    "convert",
    "convert_array",
    "convert_dataarray",
    "convert_dataset",
    "convert_units",
]

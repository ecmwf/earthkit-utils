Version 1.0 Updates
/////////////////////////


Version 1.0.4
=============

- **New field list ufunc decorator and parameters package** (:pr:`75`).
  ``earthkit.utils.decorators.fieldlist_ufunc`` applies a function to ``earthkit.data`` Field and
  FieldList values. The ``fieldlist_ufunc_kwargs`` options ``variables``, ``param_ids`` and
  ``default_variable`` set the parameter name and units of the output field from the parameter
  database. This database is the new ``earthkit.utils.parameters`` package.
- **New option for unit conversion errors** (:pr:`86`). ``convert_units``, ``convert_array``,
  ``convert_dataarray`` and ``convert_dataset`` accept ``errors="ignore"`` or ``errors="raise"``.
  The default is ``"ignore"``: a failed conversion logs a warning and returns the data unchanged.
  With ``"raise"`` a ``ValueError`` is raised instead.
- **New deprecated decorator** (:pr:`93`). ``earthkit.utils.decorators.deprecated`` warns that a
  function is deprecated. The warning category is ``earthkit.utils.decorators.DeprecatedWarning``,
  which can be filtered like other warnings.
- **Fix: unit strings with full stops** (:pr:`99`). A unit string with spaces, e.g. ``"m s-1"``, is
  now turned into ``"m*s^-1"`` instead of ``"m.s^-1"`` before it is parsed. This fixes conversions of
  unit strings containing full stops.
- **Sub-package imports** (:pr:`77`). ``import earthkit.utils`` now also imports the ``decorators``
  and ``units`` sub-packages, so ``earthkit.utils.units`` can be used without importing it
  explicitly.


Version 1.0.3
=============

- Fixed issue when creating units for the "~" character failed with pint==0.6.1 (:pr:`95`)


Version 1.0.0
=============

This is the first public release of **earthkit-utils** — a library of small,
shared utility components for the EarthKit ecosystem.

- **Units** (``earthkit.utils.units``) — unit conversion for NumPy arrays,
  xarray DataArrays, and xarray Datasets, built on Pint with support for
  UDUNITS/CF-convention notation.
- **Array utilities** (``earthkit.utils.array``) — backend-agnostic array
  helpers supporting NumPy, CuPy, PyTorch, and JAX via ``array-api-compat``,
  including namespace detection and cross-backend array conversion.
- **Decorators** (``earthkit.utils.decorators``) — reusable decorators for
  input-type dispatching, argument coercion, xarray ufunc wrapping, experimental
  API marking, and thread-safe cached properties.
- **Constants** (``earthkit.utils.constants``) — numeric conversion factors for
  degrees and radians.

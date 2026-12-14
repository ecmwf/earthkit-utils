# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from earthkit.utils.parameters._params import PARAMS

if TYPE_CHECKING:
    import xarray as xr

OUTPUT_METADATA_KEYS = ["long_name", "standard_name", "units"]

# options of xarray_ufunc_kwargs handled by xarray_ufunc itself
_XARRAY_UFUNC_OPTIONS = {"xarray_apply_ufunc_kwargs", "parameters", "attrs", "parameter_definitions"}


def _describe(value: object) -> str:
    """Describe ``value`` for an error message: its repr and type name."""
    return f"{value!r} (type {type(value).__name__})"


def _infer_output_count(func: Callable[..., Any]) -> int:
    """Infer the number of outputs of ``func`` from its return annotation.

    Returns the number of elements for a fixed-length ``tuple[...]`` annotation. In all
    other cases (no annotation, non-tuple annotation, variable-length tuple or a signature
    that cannot be inspected) 1 is returned.
    """
    import inspect
    from typing import get_args, get_origin

    try:
        annotation = inspect.signature(func).return_annotation
    except (ValueError, TypeError):
        return 1

    if annotation is inspect.Signature.empty:
        return 1

    origin = get_origin(annotation)
    if origin is tuple:
        args = get_args(annotation)
        if args and args[-1] is not Ellipsis:
            return len(args)
    return 1


def _normalise_attrs(attrs: object, count: int, is_multi_output: bool) -> list[dict[str, Any] | None]:
    """Return a list of ``count`` attribute dicts (or None) from the user specified ``attrs``.

    ``attrs`` can be None, a dict (used for all outputs) or, for multi-output functions,
    a list/tuple with one dict (or None) per output. Values set to None remove the
    corresponding attribute from the result.

    Raises
    ------
    TypeError
        If ``attrs`` has an invalid type: it is not None, not a dict and, for multi-output
        functions, neither a list/tuple of dicts nor None values.
    ValueError
        If, for a multi-output function, the length of ``attrs`` does not match ``count``.
    """
    if attrs is None:
        return [None] * count
    if isinstance(attrs, dict):
        return [attrs] * count

    if isinstance(attrs, (tuple, list)):
        if not is_multi_output:
            raise TypeError(f"For a single-output function, 'attrs' must be a dict, got {_describe(attrs)}")
        if len(attrs) != count:
            raise ValueError(
                f"For a multi-output function, the length of 'attrs' ({len(attrs)}) must match the number "
                f"of 'parameters' ({count}), got {_describe(attrs)}"
            )
        for item in attrs:
            if not (item is None or isinstance(item, dict)):
                raise TypeError(
                    "For a multi-output function, each item of 'attrs' must be a dict or None, "
                    f"got {_describe(item)} in {_describe(attrs)}"
                )
        return list(attrs)

    if is_multi_output:
        raise TypeError(
            f"For a multi-output function, 'attrs' must be a dict or a list/tuple of dicts, got {_describe(attrs)}"
        )
    raise TypeError(f"For a single-output function, 'attrs' must be a dict, got {_describe(attrs)}")


def _resolve_param_info(
    name: str,
    attrs: dict[str, Any] | None = None,
    definitions: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Return the variable name and attributes for the output described by parameter ``name``.

    Parameters
    ----------
    name : str
        Name of the parameter in the parameter database.
    attrs : dict, optional
        Extra attributes to add to the ones defined by the parameter. They take precedence
        over the parameter metadata. Values set to None remove the attribute from the result.
    definitions : dict, optional
        Caller-supplied parameter definitions, looked up before the built-in database. See
        ``PARAMS.xarray_variable_and_metadata``. It is not modified.

    Returns
    -------
    tuple
        The variable name and the dict of attributes. Metadata with a None value is omitted.
    """
    param_name, param_attrs = PARAMS.xarray_variable_and_metadata(name, definitions=definitions)
    param_attrs = {k: v for k, v in param_attrs.items() if v is not None}
    if attrs is not None:
        param_attrs.update(attrs)
    return param_name, param_attrs


def _apply_param_metadata(da: Any, param_name: str | None, param_attrs: dict[str, Any]) -> Any:
    """Rename ``da`` to ``param_name`` and update its attributes with ``param_attrs``.

    Attributes with a None value in ``param_attrs`` are removed. The output metadata keys
    (``long_name``, ``standard_name`` and ``units``) that are not set in ``param_attrs`` are
    also removed, so that they are not inherited from the input. ``da`` is returned unchanged
    when it is not a DataArray or ``param_name`` is None.
    """
    import xarray as xr

    if isinstance(da, xr.DataArray) and param_name is not None:
        da = da.rename(param_name)
        for k, v in param_attrs.items():
            if v is not None:
                da.attrs.update({k: v})
            elif k in da.attrs:
                del da.attrs[k]

        for k in OUTPUT_METADATA_KEYS:
            if param_attrs.get(k) is None and k in da.attrs:
                del da.attrs[k]

    return da


def xarray_ufunc(
    func: Callable[..., Any],
    *args: Any,
    xarray_ufunc_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> xr.DataArray | tuple[xr.DataArray, ...]:
    """Apply ``func`` to xarray objects with :func:`xarray.apply_ufunc`.

    Parameters
    ----------
    func : callable
        The function to apply. When it returns a fixed-length tuple (as given by its return
        annotation) the result is a tuple of the same length.
    *args
        Positional arguments passed to ``func``. They are expected to be xarray objects.
    xarray_ufunc_kwargs : dict, optional
        Options controlling the call. The following keys are supported:

        - "xarray_apply_ufunc_kwargs": dict, keyword arguments passed to
          :func:`xarray.apply_ufunc`. They override the defaults (``dask="parallelized"``,
          ``keep_attrs=True``). When missing, ``output_dtypes`` is inferred from the return
          annotation of ``func`` and, for multiple outputs, the core dimensions are taken
          from the inputs.
        - "parameters": str or list/tuple of str, name(s) of the parameter(s) used to set the
          name and the ``long_name``, ``standard_name`` and ``units`` attributes of the result.
          Use a list/tuple with one item per output for multi-output functions. An empty item
          leaves that output untouched. Names are looked up in "parameter_definitions" first,
          then in the built-in parameter database.
        - "attrs": dict or list/tuple of dicts, extra attributes added to the result. A single
          dict is applied to all outputs. For multi-output functions a list/tuple with one item
          (a dict or None) per output can also be used; its length must match the number of
          "parameters". Values set to None remove the attribute. Requires "parameters". Any
          other type raises a TypeError, an invalid length a ValueError.
        - "parameter_definitions": dict, caller-supplied parameter definitions with the same
          shape as the entries of the built-in parameter database (keys are parameter names,
          values are dicts with the "variable", "units", "long_name", "standard_name" and
          "cf_units" keys, plus the optional "paramId" and "edition" keys). They take
          precedence over the built-in definitions, for this call only. This allows callers in
          other earthkit packages (e.g. earthkit-meteo) to work with parameters that have not
          yet been added to earthkit-utils; the final goal is to store all parameters in
          earthkit-utils. It is validated whenever it is given, even when "parameters" is not
          specified. The dict is not modified.

        For backward compatibility, any other key is treated as a keyword argument for
        :func:`xarray.apply_ufunc` (e.g. ``{"input_core_dims": ..., "output_dtypes": ...}``), as
        if it had been given in "xarray_apply_ufunc_kwargs". This usage is deprecated: it emits a
        :class:`DeprecationWarning` and may be removed in a future version. Entries in
        "xarray_apply_ufunc_kwargs" take precedence. The dict is not modified.
    **kwargs
        Keyword arguments passed to ``func``.

    Returns
    -------
    xarray.DataArray or tuple of xarray.DataArray
        The result of ``func``.

    Raises
    ------
    ValueError
        If "attrs" is specified without "parameters", if its length does not match the number
        of "parameters" for multi-output functions, or if a definition in
        "parameter_definitions" is missing a required key.
    TypeError
        If "attrs" has an invalid type (e.g. it is not a dict or, for multi-output functions,
        not a list/tuple of dicts), if "parameter_definitions" is not a dict or one of its
        entries is not a dict.
    KeyError
        If a name in "parameters" is neither in "parameter_definitions" nor in the parameter
        database.
    """
    import xarray as xr

    # work on a copy so that the caller's dict is never modified
    xarray_ufunc_kwargs = dict(xarray_ufunc_kwargs or {})

    # kwargs for xarray.apply_ufunc
    xarray_apply_ufunc_kwargs = xarray_ufunc_kwargs.pop("xarray_apply_ufunc_kwargs", None) or {}

    # Backward compatibility: xarray_ufunc_kwargs used to be passed directly to xarray.apply_ufunc
    # (e.g. {"input_core_dims": ..., "output_dtypes": ...}). Any key that is not one of our own
    # options is therefore still forwarded to xarray.apply_ufunc. Explicit entries in
    # "xarray_apply_ufunc_kwargs" take precedence. This usage is deprecated.
    legacy_apply_ufunc_kwargs = {k: v for k, v in xarray_ufunc_kwargs.items() if k not in _XARRAY_UFUNC_OPTIONS}
    if legacy_apply_ufunc_kwargs:
        warnings.warn(
            f"earthkit deprecated: passing the legacy key(s) {sorted(legacy_apply_ufunc_kwargs)} directly in "
            '"xarray_ufunc_kwargs" may be removed in a future version. Pass them in '
            '"xarray_apply_ufunc_kwargs" instead.',
            DeprecationWarning,
            stacklevel=2,
        )
    xarray_apply_ufunc_kwargs = {**legacy_apply_ufunc_kwargs, **xarray_apply_ufunc_kwargs}

    # Caller-supplied parameter definitions ("parameter_definitions"): names in "parameters" are
    # looked up here first, then in the built-in parameter database, so a caller definition
    # overrides a built-in one of the same name for this call only. This lets callers in other
    # earthkit packages (e.g. earthkit-meteo) use parameters not yet added to earthkit-utils;
    # the final goal is to store all parameters in earthkit-utils. It is always validated, even
    # when "parameters" is not given and the definitions are otherwise unused. The dict is not
    # modified.
    parameter_definitions = xarray_ufunc_kwargs.get("parameter_definitions")
    PARAMS.check_definitions(parameter_definitions)

    # determine the metadata to set on the resulting object(s). "parameters" can either be a
    # single parameter name (single-output functions) or a tuple/list of parameter names
    # (multi-output functions), one per output in the same order.
    param_lookup_name = xarray_ufunc_kwargs.get("parameters")
    attrs = xarray_ufunc_kwargs.get("attrs")
    param_info: list[tuple[str | None, dict[str, Any]]] = []
    if param_lookup_name:
        is_multi_output = isinstance(param_lookup_name, (tuple, list))
        names = list(param_lookup_name) if is_multi_output else [param_lookup_name]
        attrs_list = _normalise_attrs(attrs, len(names), is_multi_output)
        param_info = [
            _resolve_param_info(name, attrs=e, definitions=parameter_definitions) if name else (None, {})
            for name, e in zip(names, attrs_list)
        ]
    elif attrs is not None:
        raise ValueError(
            f"'attrs' in xarray_ufunc_kwargs requires 'parameters' to be specified, got {_describe(attrs)}"
        )

    merged: dict[str, Any] = {
        "dask": "parallelized",
        "keep_attrs": True,
    }
    merged.update(xarray_apply_ufunc_kwargs)

    if "output_dtypes" not in merged:
        output_count = _infer_output_count(func)
        merged["output_dtypes"] = [float] * output_count

    if "output_core_dims" not in merged and len(merged["output_dtypes"]) > 1:
        output_core_dims = [args[0].dims for _ in merged["output_dtypes"]]
        merged["output_core_dims"] = output_core_dims

    if "input_core_dims" not in merged and len(merged["output_dtypes"]) > 1:
        input_core_dims = [x.dims for x in args]
        merged["input_core_dims"] = input_core_dims

    r = xr.apply_ufunc(
        func,
        *args,
        kwargs=kwargs,
        **merged,
    )

    # set the name and attributes on the resulting DataArray(s) if applicable
    if len(param_info):
        if isinstance(r, tuple):
            r = tuple(
                _apply_param_metadata(da, param_name, param_attrs)
                for da, (param_name, param_attrs) in zip(r, param_info)
            )
        else:
            param_name, param_attrs = param_info[0]
            r = _apply_param_metadata(r, param_name, param_attrs)

    return r

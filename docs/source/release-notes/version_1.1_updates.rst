Version 1.1 Updates
/////////////////////////


Version 1.1.0
=============

New features
------------

- **New command line interface** (:pr:`97`). Installing earthkit-utils adds the
  ``earthkit`` command.

  .. warning::

    The command line interface is highly experimental. Its commands and options may change or be
    removed in future releases without notice.

  - earthkit-utils itself provides ``earthkit info``, which lists the installed earthkit packages,
    their versions and the commands each one provides.
  - Commands that read and write data share the same arguments: ``--source/-s`` and
    ``--target/-t``.
  - Other earthkit packages can add their own commands to ``earthkit``. If one package cannot be
    loaded, the commands of the other packages still work. No other earthkit package has released
    command line commands yet.
  - See :doc:`/concepts/cli`.

- **Metadata settings for earthkit-meteo** (:pr:`94`). ``xarray_ufunc`` and ``fieldlist_ufunc`` can
  now set the metadata of the result.

  - ``xarray_ufunc_kwargs`` accepts the ``parameters``, ``attrs`` and ``parameter_definitions``
    options. ``parameters`` names the output parameter: the result is renamed and its ``long_name``,
    ``standard_name`` and ``units`` come from the parameter database. ``attrs`` adds extra
    attributes; an attribute set to ``None`` is removed.
  - ``fieldlist_ufunc_kwargs`` accepts ``parameter_definitions`` next to its existing options.
  - ``parameter_definitions`` holds definitions given by the caller. They are looked up before the
    built-in ones, so they override them for that call only.
  - The built-in parameter database is much larger.


Changes / Breaking changes
--------------------------

- ``earthkit.utils.parameters.FIELD_PARAMS`` is now called ``earthkit.utils.parameters.PARAMS``
  (:pr:`94`). There is no alias for the old name, so code using it must be updated.
- The ``fieldlist_ufunc_kwargs`` options ``variables`` and ``default_variable`` are renamed
  ``parameters`` and ``default_parameter`` (:pr:`94`). There are no aliases for the old names, so
  code using them must be updated. The ``param_ids`` option is unchanged.
- Passing ``xarray.apply_ufunc`` options directly as extra keys of ``xarray_ufunc_kwargs`` is
  deprecated (:pr:`94`). It still works, but warns with a ``DeprecationWarning``. Move such options
  into ``xarray_ufunc_kwargs["xarray_apply_ufunc_kwargs"]``.


Typing
------

- The package now has complete type annotations (:pr:`113`). Only type hints are added: there is no
  new dependency.
- ``StrUnits.__eq__`` and ``PintUnits.__eq__`` now return ``NotImplemented`` for unsupported operand
  types, instead of trying to parse them (:pr:`113`).


Dependencies
------------

- New required dependency: ``click>=8.1``, used by the ``earthkit`` command line interface.

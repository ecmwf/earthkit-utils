Command line interface
======================

.. warning::

   The ``earthkit`` command line interface is in development. earthkit-utils provides the ``earthkit`` command,
   its ``info`` command and the shared arguments, but the other commands described here, e.g. ``earthkit ls`` or
   ``earthkit regrid``, are contributed by earthkit packages whose command line support has not been released
   yet. Until it is, ``earthkit -h`` only lists ``info``, and the examples on this page do not run.

earthkit-utils provides the ``earthkit`` command line tool, which is shared by the whole earthkit ecosystem.
earthkit-utils itself only provides the ``earthkit info`` command: the other commands are contributed by the
installed earthkit packages, e.g. ``earthkit ls`` by earthkit-data and ``earthkit regrid`` by earthkit-geo.

All the commands follow the same standards, described on this page: how data is read and written, and how data is
selected. See :doc:`cli-developers` to add commands to ``earthkit`` from a package, and the `earthkit
documentation <https://earthkit.readthedocs.io/en/latest/tutorials/cli.html>`_ for the commands of all the earthkit
packages.

The ``earthkit`` command
------------------------

Installing earthkit-utils installs the ``earthkit`` command. The commands of the other earthkit packages are
available as soon as the packages are installed:

.. code:: bash

   earthkit -h               # list the commands
   earthkit COMMAND -h       # help of a command
   earthkit info             # installed earthkit packages, their versions and their commands
   earthkit -V               # version of earthkit-utils

.. code:: console

   $ earthkit info
   earthkit-data   1.3.0  (commands: convert, isel, ls, order_by, sel)
   earthkit-geo    0.6.0  (commands: regrid)
   earthkit-utils  1.1.0  (commands: info)

If the commands of a package cannot be loaded, e.g. because of a missing dependency, the commands of the other
packages keep working. ``earthkit -h`` prints a warning naming the package and the error, ``earthkit info`` shows
the error next to the package, and an unknown command is reported with the packages that may provide it:

.. code:: console

   $ earthkit info
   earthkit-mypackage  0.1.0  (failed to load: ModuleNotFoundError: No module named 'scipy')
   earthkit-utils      1.1.0  (commands: info)

Common arguments
----------------

The commands read and write data with the same arguments:

.. list-table::
   :header-rows: 1
   :widths: 30 10 60

   * - Argument
     - Short flag
     - Value
   * - ``SOURCE`` (positional), ``--source`` (option)
     - ``-s``
     - The data to read, as ``[NAME:]VALUE``, repeatable, see `Sources`_.
   * - ``TARGET`` (positional), ``--target`` (option)
     - ``-t``
     - Where to write the result, as ``[NAME:]VALUE``, see `Targets`_.
   * - ``--profile``
     - ``-p``
     - Profile name or YAML file used to open the data with Xarray, repeatable, see `Profiles and indexes`_.
   * - ``--index``
     - ``-i``
     - Integer, comma-separated list or slice selecting items by position, see `Profiles and indexes`_.

.. _cli-short-flags:

Short flags
~~~~~~~~~~~

Only the common arguments have short flags, so that a short flag means the same in every command. All the other
options of the commands are long-only, apart from ``-h``/``--help``, which every command has, and the
``-V``/``--version`` option of ``earthkit`` itself. Commands with several sources or targets name each of them,
e.g. ``--source-1`` and ``--source-2``, which have no short flag.

Sources
~~~~~~~

A source is given as ``[NAME:]VALUE``, split on the first ``:``. ``NAME`` is the name of an earthkit-data
source, ``file`` if not given, and ``VALUE`` gives its arguments:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Value
     - ``earthkit.data.from_source`` call
   * - ``input.grib``
     - ``from_source("file", "input.grib")``
   * - ``'data/*.nc'``
     - ``from_source("file", "data/*.nc")``, a glob pattern
   * - ``url:https://myhost.int/file.nc``
     - ``from_source("url", "https://myhost.int/file.nc")``
   * - ``'mars:{"param": "2t", "levtype": "sfc"}'``
     - ``from_source("mars", request={"param": "2t", "levtype": "sfc"})``
   * - ``'cds:{"dataset": "reanalysis-era5-single-levels", "variable": "2t"}'``
     - ``from_source("cds", "reanalysis-era5-single-levels", request={"variable": "2t"})``
   * - ``'mars:[{"param": "2t"}, {"param": "msl"}]'``
     - ``from_source("mars", request=[{"param": "2t"}, {"param": "msl"}])``
   * - ``-``
     - ``from_source("stream", sys.stdin.buffer)``, GRIB data read from stdin
   * - ``a.grib b.grib``
     - ``from_source("multi", from_source("file", "a.grib"), from_source("file", "b.grib"))``

- A JSON ``VALUE``, either an object or a list of objects, is passed as the ``request`` of the source. Its
  ``dataset`` key, if any, is passed as the first argument instead, and must be the same in all the requests of
  a list. A ``file`` source takes a path, not JSON.
- Any other ``VALUE`` is passed as the first argument of the source. ``NAME:`` alone calls the source without
  arguments.
- The paths of ``file`` sources, or the glob patterns, must match existing files. ``~`` is expanded.
- ``-`` reads from stdin, which must be piped, e.g. ``cat in.grib | earthkit ls -``.
- Several sources, given as several values of the positional argument or by repeating the option, are merged
  into a single ``multi`` source.

``NAME`` must start with a letter and contain only letters, digits, ``_`` and ``-``. Anything else before the
first ``:`` is part of ``VALUE``, e.g. ``./data:2020.nc`` is a file. Prefix paths starting with a Windows drive
letter with ``file:``, e.g. ``file:C:\data\input.grib``, as ``C`` would otherwise be taken as the name of the
source.

The sources are opened while the command line is parsed, before the command runs. Invalid values, e.g. a
missing file or invalid JSON, are reported as usage errors.

Targets
~~~~~~~

A target is also given as ``[NAME:]VALUE``, with ``NAME`` the name of an earthkit-data target, ``file`` if not
given:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Value
     - ``earthkit.data.to_target`` call
   * - ``output.grib``
     - ``to_target("file", "output.grib", data=...)``
   * - ``'file:{"file": "out.grib", "append": true}'``
     - ``to_target("file", file="out.grib", append=True, data=...)``
   * - ``'zarr:{"xarray_to_zarr_kwargs": {"store": "out.zarr"}}'``
     - ``to_target("zarr", xarray_to_zarr_kwargs={"store": "out.zarr"}, data=...)``
   * - ``-``
     - ``to_target("file", sys.stdout.buffer, data=...)``, written to stdout

A JSON ``VALUE`` must be an object, passed as the keyword arguments of the target. The path of a ``file``
target must not be a directory.

Profiles and indexes
~~~~~~~~~~~~~~~~~~~~

``--profile``/``-p`` gives the profile used to open the data with Xarray, and can be repeated. Each value is the
name of an earthkit-data built-in profile, e.g. ``earthkit`` or ``mars``, or the path of a YAML file holding a
profile. Several profiles are layered in order, each overriding the options of the previous ones.

``--index``/``-i`` selects items by position, starting at 0:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Index
   * - ``3``
     - ``3``
   * - ``4,5,8``
     - ``[4, 5, 8]``
   * - ``1:7``, ``::2``, ``-3:``
     - ``slice(1, 7)``, ``slice(None, None, 2)``, ``slice(-3, None)``: slices exclude their stop, as in Python

The step of a slice cannot be 0. Invalid values are reported as usage errors.

.. _cli-selection-syntax:

Selection syntax
----------------

Commands select data either by value or by position, with slices that follow the convention of the
corresponding Python methods:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Selection
     - Commands
     - Slices
   * - By value
     - ``earthkit sel``
     - Include their stop, as ``FieldList.sel`` and ``xarray.Dataset.sel``.
   * - By position
     - ``earthkit isel``, ``--index``
     - Exclude their stop, as in Python indexing, see `Profiles and indexes`_.

Selecting by value
~~~~~~~~~~~~~~~~~~

The conditions of ``earthkit sel`` are given as ``--KEY VALUE`` or ``--KEY=VALUE``, where ``KEY`` is an
earthkit-data metadata key for GRIB and BUFR data, or a coordinate name for NetCDF data. ``VALUE`` is a scalar, a
comma-separated list or a slice ``START:STOP[:STEP]``:

.. code:: bash

   earthkit sel in.grib out.grib --parameter.variable t                   # scalar
   earthkit sel in.grib out.grib --parameter.variable t,u                 # list
   earthkit sel in.grib out.grib --vertical.level 300:500                 # 300, 400 and 500
   earthkit sel in.grib out.grib --vertical.level 300:700:200             # 300, 500 and 700
   earthkit sel in.grib out.grib --vertical.level 700:                    # 700 and above
   earthkit sel in.grib out.grib --vertical.level :500                    # 500 and below
   earthkit sel in.grib out.grib --time.valid_datetime '2020-12-21T12:00:2020-12-21T18:00'   # date-time slice
   earthkit sel in.grib out.grib --vertical.level 300:500,850             # integer slice in a list

   # Quoting decides the type of the bounds
   earthkit sel in.nc out.nc --year 2000:2001          # slice(2000, 2001)
   earthkit sel in.nc out.nc --year '"2000":"2001"'    # slice("2000", "2001")

- Slices include their stop. The bounds are numbers, ISO date-times or quoted strings, of the same type, and
  either bound can be left out.
- A step needs integer bounds, and selects the values from ``START`` to ``STOP`` by ``STEP``.
- An integer slice in a list stands for every integer from its start to its stop, e.g. ``300:500,850`` selects
  all the integer values from 300 to 500, and 850.
- A single ISO date-time, e.g. ``2020-12-21T21:00:00``, is a value, not a slice.
- Scalars and list items are compared after conversion to the type of the metadata, so ``01400`` keeps its
  leading zero for string keys.
- Conditions on different keys are combined with AND, and each key can only be given once.

Commands of other packages that select data by value follow the same syntax.

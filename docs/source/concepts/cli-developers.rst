Writing earthkit commands
=========================

.. warning::

   The ``earthkit`` command line interface is in development. earthkit-utils provides the ``earthkit`` command,
   its ``info`` command and the shared arguments, but the other commands described here, e.g. ``earthkit ls`` or
   ``earthkit regrid``, are contributed by earthkit packages whose command line support has not been released
   yet. Until it is, ``earthkit -h`` only lists ``info``, and the examples on this page do not run.

This page is for the developers of earthkit packages: it describes how a package adds commands to the ``earthkit``
command line tool, and the conventions that the commands follow, so that they behave consistently. See
:doc:`cli` for the standards seen by the users, e.g. how sources and targets are given, and
:doc:`../tutorials/cli-commands` for a step-by-step guide to writing commands.

The ``earthkit`` group
----------------------

The ``earthkit`` console script, installed by earthkit-utils, runs the `click <https://click.palletsprojects.com>`_
group :data:`earthkit.cli.main.earthkit`. Every command is registered on this group.

The ``earthkit.cli`` namespace package
--------------------------------------

``earthkit.cli`` is a *namespace package*: it has no ``__init__.py``, so that every earthkit package can install
modules into it. earthkit-utils installs ``earthkit/cli/main.py``, which defines the ``earthkit`` group, and
``earthkit/cli/standard_args.py``, and each package that contributes commands installs a module named after the
package:

.. code:: text

   earthkit/cli/
   ├── main.py             # earthkit-utils: the earthkit group and the info command
   ├── standard_args.py    # earthkit-utils: shared arguments and options
   ├── data.py             # earthkit-data: ls, convert, sel, isel, order_by
   ├── plots.py            # earthkit-plots: plot
   ├── geo/                # earthkit-geo, as a sub-package
   │   ├── __init__.py     #   imports the submodules below
   │   └── grids.py        #   regrid
   └── transforms/         # earthkit-transforms, as a sub-package
       ├── __init__.py
       ├── _tools.py       #   private helpers, ignored by the discovery
       └── temporal.py     #   daily-agg, monthly-agg, yearly-agg

A command module registers its commands on the shared group when it is imported:

.. code:: python

   # earthkit/cli/mypackage.py, shipped by earthkit-mypackage
   import click

   from earthkit.cli.main import earthkit

   @earthkit.command()
   @click.argument("path")
   def describe(path):
       """Describe the data in PATH."""
       import earthkit.mypackage as ekm

       click.echo(ekm.describe(path))

which makes ``earthkit describe`` available once earthkit-mypackage is installed. Name the module after the
package without its ``earthkit-`` prefix. ``earthkit info`` finds the package that installs the module from the
files recorded for it, and falls back to this naming convention when they are not recorded, e.g. for an editable
install.

A package with many commands can install a sub-package ``earthkit/cli/<name>/`` instead, whose ``__init__.py``
imports the modules that define the commands, usually mirroring the submodules of the package, e.g.
``earthkit.cli.geo.grids`` for ``earthkit.geo.grids``. Only ``earthkit.cli.<name>`` itself is imported by
the discovery, and the commands of all its submodules are attributed to the package that installs it.

.. warning::

   Neither ``earthkit/`` nor ``earthkit/cli/`` may contain an ``__init__.py``. Shipping one makes ``earthkit`` or
   ``earthkit.cli`` a regular package, which hides the modules of all the other packages, or, if it is installed in
   another directory than earthkit-utils, makes the ``earthkit`` command itself fail.

Discovery of the commands
~~~~~~~~~~~~~~~~~~~~~~~~~

The ``earthkit`` group, an :class:`earthkit.cli.main.EarthkitCLI`, imports the command modules the first time
the commands are needed, e.g. to list them for ``earthkit -h`` or to run one of them. It imports every module
of ``earthkit.cli`` returned by :func:`earthkit.cli.main.command_modules`, in alphabetical order, except:

- ``main`` and ``standard_args``, the modules of earthkit-utils,
- modules whose name starts with an underscore, which can hold private helpers.

Command names are shared by all the packages. If two modules register a command with the same name, the first
one imported wins, and a warning is emitted for the other one.

A module that fails to import, e.g. because of a missing dependency, is skipped, so that the commands of the
other packages keep working. Running another command stays silent; ``earthkit -h`` prints a warning naming the
package and the error on stderr, ``earthkit info`` shows the error next to the package, and the error for an
unknown command names the packages whose commands could not be loaded.

.. _cli-keeping-fast:

Keeping the command line fast
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

As every command module is imported to list or run any command, the command modules live outside of the
``earthkit.<package>`` packages, so that importing them does not run the ``__init__.py`` of the packages. Only
import `click <https://click.palletsprojects.com>`_, ``earthkit.cli`` and light standard library modules at
module level, and import anything else, including the package itself, inside the command functions. Otherwise
``earthkit -h`` becomes slow, and a missing optional dependency of the package would make all its commands
unavailable, rather than only the command that needs it.

Packaging
~~~~~~~~~

The ``earthkit.cli`` modules must be included in the distribution of the package, which depends on
earthkit-utils, e.g. with setuptools:

.. code:: toml

   [project]
   dependencies = ["earthkit-data", "earthkit-utils"]

   [tool.setuptools.packages.find]
   include = ["earthkit.mypackage*", "earthkit.cli*"]
   where = ["src/"]

The trailing ``*`` includes the sub-packages, e.g. ``earthkit.cli.mypackage`` when the commands are in a
sub-package. No entry point is needed: installing the module into ``earthkit/cli/`` is enough for the command to
be found.

Common arguments
----------------

:mod:`earthkit.cli.standard_args` defines the arguments and options shared by the earthkit commands, described for
the users in :doc:`cli`. They are plain `click <https://click.palletsprojects.com>`_ decorators, which the
packages import and reuse on any number of commands.

.. list-table::
   :header-rows: 1
   :widths: 18 8 24 22 28

   * - Argument
     - Short flag
     - Defined by
     - Value
     - Used by
   * - ``SOURCE`` (positional), ``--source`` (option)
     - ``-s``
     - :func:`~earthkit.cli.standard_args.source_options`
     - ``[NAME:]VALUE``, repeatable. The command gets the object returned by
       :func:`earthkit.data.from_source() <earthkit-data:from_source>`.
     - ``ls``, ``convert``, ``sel``, ``isel``, ``order_by``, ``daily-agg``, ``monthly-agg``, ``yearly-agg``,
       ``regrid``, ``plot``
   * - ``TARGET`` (positional), ``--target`` (option)
     - ``-t``
     - :func:`~earthkit.cli.standard_args.target_options`
     - ``[NAME:]VALUE``. The command gets a :class:`~earthkit.cli.standard_args.Target`.
     - ``convert``, ``sel``, ``isel``, ``order_by``, ``daily-agg``, ``monthly-agg``, ``yearly-agg``,
       ``regrid``
   * - ``--profile``
     - ``-p``
     - :data:`~earthkit.cli.standard_args.profile_option`
     - Profile name or YAML file, repeatable. The command gets a list, or ``None``.
     - ``convert``, ``daily-agg``, ``monthly-agg``, ``yearly-agg``
   * - ``--index``
     - ``-i``
     - :data:`~earthkit.cli.standard_args.index_option`
     - Integer, comma-separated list or slice. The command gets an ``int``, a list of ints, a ``slice``, or
       ``None``.
     - ``plot``

Helpers
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Helper
     - Description
   * - :func:`~earthkit.cli.standard_args.add_options`
     - Applies a list of arguments and options to a command, in the order they are listed.
   * - :func:`~earthkit.cli.standard_args.split_csv`
     - Callback of a repeatable option taking comma-separated values, turning ``--keys a,b --keys c`` into
       ``["a", "b", "c"]``.
   * - :data:`~earthkit.cli.standard_args.SOURCE_HELP`, :data:`~earthkit.cli.standard_args.TARGET_HELP`
     - The shared descriptions of a source and of a target. Click arguments have no help, so commands with a
       positional ``SOURCE`` or ``TARGET`` build their help from these, e.g. ``f"SOURCE: {SOURCE_HELP}"``.
   * - :func:`~earthkit.cli.standard_args.parse_index`
     - Parses an index, as ``--index`` does, for commands taking indexes in other options.

A typical command reads a source and writes to a target:

.. code:: python

   import click

   from earthkit.cli.main import earthkit
   from earthkit.cli.standard_args import SOURCE_HELP, TARGET_HELP, add_options, source_options, target_options

   @earthkit.command(
       help=f"""Compute the time mean of SOURCE and write it to TARGET.

   SOURCE: {SOURCE_HELP}

   TARGET: {TARGET_HELP}
   """
   )
   @add_options([source_options(positional=True), target_options(positional=True)])
   def time_mean(source, target):
       target.to_target(source.to_xarray().mean("time"))

.. code:: bash

   earthkit time-mean input.grib output.nc

Options and positional arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, :func:`~earthkit.cli.standard_args.source_options` and
:func:`~earthkit.cli.standard_args.target_options` add required options, named after their ``name`` argument,
with dashes instead of underscores. The default ``source`` and ``target`` also have the short flags ``-s`` and
``-t``. A command with several sources or targets gives each of them a different name:

.. code:: python

   @earthkit.command()
   @add_options([source_options("source_1"), source_options("source_2"), target_options()])
   def combine(source_1, source_2, target): ...

.. code:: bash

   earthkit combine --source-1 a.grib --source-2 b.grib -t out.grib

With ``positional=True``, they add positional arguments instead, named after ``name`` in upper case, e.g.
``SOURCE`` and ``TARGET``:

.. code:: bash

   earthkit copy a.grib b.grib out.grib    # SOURCE... TARGET

A positional source takes one or more values, so a command can only have one: a second one raises a
:class:`TypeError` when the command is defined. Click arguments have no help of their own, so describe them in the
help of the command with :data:`~earthkit.cli.standard_args.SOURCE_HELP` and
:data:`~earthkit.cli.standard_args.TARGET_HELP`.

Sources and targets
~~~~~~~~~~~~~~~~~~~

The sources are opened while the command line is parsed, before the command runs, and the command gets the object
returned by ``earthkit.data.from_source``. Invalid values, e.g. a missing file or invalid JSON, are reported as
usage errors.

The command gets a :class:`~earthkit.cli.standard_args.Target`, and writes data to it with
:meth:`~earthkit.cli.standard_args.Target.to_target`. Keyword arguments given to ``to_target`` are added to
those of the target, and take precedence over them, e.g. earthkit-data writes NetCDF data to stdout with:

.. code:: python

   target.to_target(dataset, encoder="netcdf")

Conventions
-----------

Commands contributed by the earthkit packages follow these conventions:

- Use the common arguments of :mod:`earthkit.cli.standard_args` where they fit, so that all commands read and
  write data in the same way.
- Only the common arguments have short flags: make the other options long-only, see :ref:`cli-short-flags`.
- Keep the command modules light, and import heavy modules inside the commands, see
  `Keeping the command line fast`_.
- In a sub-package of commands, mirror the structure of the package the commands wrap, e.g.
  ``earthkit.cli.transforms.temporal`` for the commands wrapping ``earthkit.transforms.temporal``.
- Select data with the :ref:`cli-selection-syntax`: slices include their stop when selecting by value, and exclude
  it when selecting by position.
- Describe positional ``SOURCE`` and ``TARGET`` arguments in the help of the command with
  :data:`~earthkit.cli.standard_args.SOURCE_HELP` and :data:`~earthkit.cli.standard_args.TARGET_HELP`, and end
  the help with examples, in a paragraph starting with click's ``\b`` marker so that they are not rewrapped.
- Leave options that wrap the arguments of a function without a default (``None``), and only pass on the options
  that are given, so that the defaults of the function apply rather than duplicating them in the command.
- Report invalid input with :class:`click.BadParameter`, :class:`click.UsageError` or
  :class:`click.ClickException`, which click prints as an error message rather than a traceback.
- Test the commands with :class:`click.testing.CliRunner`, invoking the shared group after importing the command
  module:

  .. code:: python

     from click.testing import CliRunner

     import earthkit.cli.mypackage  # noqa: F401, registers the commands
     from earthkit.cli.main import earthkit

     def test_describe(tmp_path):
         result = CliRunner().invoke(earthkit, ["describe", "input.grib"])
         assert result.exit_code == 0, result.output

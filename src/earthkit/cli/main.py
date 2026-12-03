# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The ``earthkit`` command line interface.

``earthkit`` is a single :mod:`click` group shared by the whole earthkit ecosystem. ``earthkit.cli`` is a
namespace package (it has no ``__init__.py``) that is shared by all earthkit packages: each package contributes
commands by installing a module ``earthkit/cli/<name>.py`` that registers them on the group::

    # earthkit/cli/data.py (shipped by earthkit-data)
    import click

    from earthkit.cli.main import earthkit

    @earthkit.command()
    @click.argument("filename")
    def ls(filename):
        ...

which makes ``earthkit ls <file>`` available once earthkit-data is installed. All modules of ``earthkit.cli``
are imported when the commands are needed (e.g. for ``earthkit -h``), which runs the decorators. Modules
starting with an underscore, and the modules of earthkit-utils itself (``main`` and ``standard_args``), are
ignored. Commands should use the shared arguments and options of :mod:`earthkit.cli.standard_args` where they fit.

A package with many commands can instead install a sub-package ``earthkit/cli/<name>/``, whose
``__init__.py`` imports the submodules that register the commands. Only ``earthkit.cli.<name>`` itself is
imported by the discovery, and the commands of all its submodules are attributed to the package that installs it.

Because these modules live outside of the ``earthkit.<package>`` packages, importing them does not run the
``__init__`` of those packages. They should only import :mod:`click` and light standard library modules at
module level and import any heavy dependency (including the contributing package itself) inside the command
functions, so that ``earthkit -h`` stays fast. A module that fails to import is skipped, so that a broken
package does not break the commands of the other packages: it is reported when the commands are listed, by
``earthkit info``, and in the error for an unknown command.

Neither ``earthkit`` nor ``earthkit.cli`` may have an ``__init__.py``: a package that ships one hides the modules
of all the other packages.
"""

from __future__ import annotations

import functools
import importlib
import re
import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import click

__all__ = ["EarthkitCLI", "command_modules", "distribution", "earthkit", "main"]

#: Modules of ``earthkit.cli`` that are not command modules.
_RESERVED = frozenset({"main", "standard_args"})


def command_modules() -> list[str]:
    """Return the sorted names of the ``earthkit.cli`` modules, as merged from all installed packages."""
    import pkgutil

    import earthkit.cli as namespace

    return sorted(
        info.name
        for info in pkgutil.iter_modules(list(namespace.__path__))
        if not info.name.startswith("_") and info.name not in _RESERVED
    )


def _normalise(name: str) -> str:
    """Return the normalised name of a distribution, e.g. ``earthkit-data`` for ``earthkit_data``."""
    return re.sub(r"[-_.]+", "-", name).lower()


@functools.cache
def _installed_modules() -> dict[str, str]:
    """Return the distributions that install the ``earthkit.cli`` modules, by module name.

    Read from the files recorded for the installed distributions. Editable installs do not record their files,
    so their modules are missing.
    """
    from importlib import metadata

    owners: dict[str, str] = {}
    for dist in metadata.distributions():
        for file in dist.files or ():
            if len(file.parts) > 2 and file.parts[:2] == ("earthkit", "cli") and not file.parts[2].startswith("_"):
                owners.setdefault(file.parts[2].removesuffix(".py"), _normalise(dist.metadata["Name"] or ""))
    return owners


def distribution(module: str) -> str:
    """Return the name of the distribution that installs the ``earthkit.cli`` module ``module``.

    Falls back to ``earthkit-<module>``, the naming convention of the command modules, when the files of the
    distribution are not recorded, e.g. for an editable install.
    """
    if module in _RESERVED:
        return "earthkit-utils"
    return _installed_modules().get(module, f"earthkit-{module}")


def _installed_packages() -> dict[str, str]:
    """Return the versions of the installed earthkit distributions, by normalised name."""
    from importlib import metadata

    packages: dict[str, str] = {}
    for dist in metadata.distributions():
        name = _normalise(dist.metadata["Name"] or "")
        if name == "earthkit" or name.startswith("earthkit-"):
            packages.setdefault(name, dist.version)
    return packages


class EarthkitCLI(click.Group):
    """
    A :class:`click.Group` that imports all ``earthkit.cli`` modules on first use.

    The modules register their commands on the group when they are imported. If two commands are registered
    under the same name, the first one wins and a warning is emitted.

    A module that fails to import, e.g. because of a missing dependency, is skipped, so that the commands of the
    other packages keep working. Running another command stays silent; listing the commands (``earthkit -h``)
    prints a warning on stderr, ``earthkit info`` shows the error next to the package, and the error for an
    unknown command names the packages that failed, as they may provide it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._discovered = False
        self._warned = False
        #: The modules that failed to import, by name, with their error.
        self._failed: dict[str, Exception] = {}

    @property
    def failed(self) -> Mapping[str, Exception]:
        """The ``earthkit.cli`` modules that failed to import, by name, with their error."""
        return MappingProxyType(self._failed)

    def add_command(self, cmd: click.Command, name: str | None = None) -> None:
        key = name or cmd.name
        if key in self.commands and self.commands[key] is not cmd:
            origin = getattr(cmd.callback, "__module__", None) or "unknown module"
            warnings.warn(f"Ignoring duplicate earthkit command '{key}' from {origin}", stacklevel=2)
            return
        super().add_command(cmd, name)

    def discover(self) -> None:
        """Import the ``earthkit.cli`` modules, once, which registers their commands on the group."""
        if self._discovered:
            return
        self._discovered = True
        _check_namespace()
        for name in command_modules():
            try:
                importlib.import_module(f"earthkit.cli.{name}")
            except Exception as error:  # a broken package must not break the commands of the other packages
                self._failed[name] = error

    def _warn_failed(self) -> None:
        """Print a warning on stderr for each module that failed to import, once."""
        if self._warned:
            return
        self._warned = True
        for name, error in self._failed.items():
            click.echo(
                f"Warning: the commands of {distribution(name)} could not be loaded: {_describe(error)}", err=True
            )

    def list_commands(self, ctx: click.Context) -> list[str]:
        self.discover()
        if not ctx.resilient_parsing:  # not during shell completion
            self._warn_failed()
        return super().list_commands(ctx)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        self.discover()
        return super().get_command(ctx, cmd_name)

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        try:
            return super().resolve_command(ctx, args)
        except click.UsageError as error:
            # An unknown command may be one of those of a module that failed to import
            if self._failed and args and not args[0].startswith("-") and args[0] not in self.commands:
                packages = ", ".join(distribution(name) for name in self._failed)
                error.message += f" It may be provided by {packages}, whose commands could not be loaded."
            raise


def _describe(error: Exception) -> str:
    """Return the type and message of ``error``, e.g. ``ModuleNotFoundError: No module named 'scipy'``."""
    return f"{type(error).__name__}: {error}"


def _check_namespace() -> None:
    """Warn if ``earthkit`` or ``earthkit.cli`` is a regular package, which hides the modules of other packages.

    This only catches an ``__init__.py`` next to earthkit-utils: one on another entry of ``sys.path`` makes
    ``earthkit.cli.main`` itself impossible to import, before any of this code runs.
    """
    import earthkit
    import earthkit.cli

    for package in (earthkit, earthkit.cli):
        if getattr(package, "__file__", None):
            click.echo(
                f"Warning: {package.__name__} must be a namespace package, but {package.__file__} makes it a "
                "regular package, which hides the earthkit commands installed elsewhere",
                err=True,
            )


@click.group(cls=EarthkitCLI, name="earthkit", context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(
    None,
    "-V",
    "--version",
    package_name="earthkit-utils",
    prog_name="earthkit-utils",
    message="%(prog)s %(version)s (run 'earthkit info' for the versions of the other earthkit packages)",
)
def earthkit() -> None:
    """Command line interface for the earthkit ecosystem.

    Commands are provided by the installed earthkit packages. Run 'earthkit info' to see which packages are
    installed and which commands each of them provides.
    """


@earthkit.command()
def info() -> None:
    """List the installed earthkit packages, their versions and the commands they provide."""
    earthkit.discover()
    commands: dict[str, list[str]] = {}
    for cmd_name, command in earthkit.commands.items():
        module = getattr(command.callback, "__module__", None) or ""
        if module.startswith("earthkit.cli."):
            # Commands may be defined in submodules of a command package, e.g. earthkit.cli.transforms.temporal
            commands.setdefault(distribution(module.split(".")[2]), []).append(cmd_name)
    failed = {distribution(name): error for name, error in earthkit.failed.items()}

    packages = _installed_packages()
    names = sorted({*packages, *commands, *failed})
    width = max(len(name) for name in names)
    for name in names:
        line = f"{name:<{width}}  {packages.get(name, 'unknown')}"
        if name in commands:
            line += f"  (commands: {', '.join(sorted(commands[name]))})"
        if name in failed:
            line += f"  (failed to load: {_describe(failed[name])})"
        click.echo(line)


def main() -> None:
    """Console script entry point for the ``earthkit`` command."""
    earthkit(prog_name="earthkit")


if __name__ == "__main__":
    # Run the importable module, so that the command modules register on the same group that runs here.
    from earthkit.cli.main import main as _main

    _main()

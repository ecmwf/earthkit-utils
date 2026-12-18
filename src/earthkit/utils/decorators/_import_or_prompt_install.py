from importlib import import_module


def import_or_prompt_install(package, pypi_name):
    try:
        return import_module(package)
    except ImportError as e:
        raise RuntimeError(
            f"'{package}' is required for this functionality. Please install it using 'pip install {pypi_name}'"
        ) from e

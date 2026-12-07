"""Check that the installed src-layout package is discoverable."""

from importlib import import_module


def test_package_is_importable() -> None:
    """Importing the package must not need credentials or model downloads."""
    package = import_module("research_radar")
    assert package.__name__ == "research_radar"
    assert package.__file__ is not None

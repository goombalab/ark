"""Release package discovery excludes repository-only helpers."""

from pathlib import Path

from setuptools import find_packages


def test_release_package_discovery_excludes_test_helpers():
    repository = Path(__file__).resolve().parents[1]
    packages = find_packages(
        where=str(repository),
        exclude=("tests", "tests.*", "fla.models.samba original"),
    )
    assert "fla" in packages
    assert not any(name == "tests" or name.startswith("tests.") for name in packages)
    assert "fla.models.samba original" not in packages
    assert all(
        component.isidentifier()
        for package in packages
        for component in package.split(".")
    )


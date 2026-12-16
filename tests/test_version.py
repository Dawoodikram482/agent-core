"""The package exposes the version it was installed with."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import agent_core

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def test_version_is_the_installed_distribution_version() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    assert project["name"] == agent_core.DISTRIBUTION
    assert agent_core.__version__ == version(agent_core.DISTRIBUTION) == project["version"]

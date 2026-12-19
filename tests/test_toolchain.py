"""Toolchain versions CI and the image must share."""

import re

import yaml

from printer.support.paths import PROJECT_ROOT


def test_ci_installs_the_images_uv() -> None:
    """One uv reads uv.lock in both, so CI's --locked vouches for the image's sync."""
    image = re.search(r"astral-sh/uv:([\d.]+)", (PROJECT_ROOT / "Dockerfile").read_text())
    assert image is not None
    workflow_dir = PROJECT_ROOT / ".github" / "workflows"
    workflows = [*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")]
    pins = [
        (workflow.name, step.get("with", {}).get("version"))
        for workflow in workflows
        for job in yaml.safe_load(workflow.read_text())["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    assert pins
    for name, version in pins:
        assert version == image[1], f"{name}: setup-uv version {version!r}, image {image[1]}"

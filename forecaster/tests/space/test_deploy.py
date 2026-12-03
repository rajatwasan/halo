import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from forecaster.space.deploy import deploy_space, stage_bundle


def test_staged_bundle_contains_only_the_space_and_shared_contract(tmp_path):
    bundle = tmp_path / "bundle"
    stage_bundle(bundle)
    files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    assert {
        "app.py",
        "requirements.txt",
        "README.md",
        "forecaster/__init__.py",
        "forecaster/schema.py",
        "forecaster/metrics.py",
    } <= files
    assert any(name.endswith("summary.json") for name in files)
    assert not any(name.startswith(("halo/", ".git/", "forecaster/tests/")) or name.endswith(".pyc") for name in files)
    assert not any("TOKEN" in name or name.endswith(".env") for name in files)
    assert all(p.stat().st_size < 10_000_000 for p in bundle.rglob("*") if p.is_file())
    with pytest.raises(FileExistsError):
        stage_bundle(bundle)


class FakeHub:
    def __init__(self, private=True):
        self.private = private
        self.calls = []

    def repo_info(self, **kwargs):
        self.calls.append(("repo_info", kwargs))
        return SimpleNamespace(private=self.private)

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))
        path = Path(kwargs["folder_path"])
        assert (path / "app.py").exists()
        summary = json.loads((path / "fixtures/results/base/summary.json").read_text())
        assert summary["config"]["fixture"] is True


def test_deploy_refuses_public_space_before_any_upload_or_creation():
    hub = FakeHub(private=False)
    with pytest.raises(ValueError, match="public"):
        deploy_space("owner/agentic-forecaster", hub)
    assert [name for name, _ in hub.calls] == ["repo_info"]


def test_deploy_uses_private_free_cpu_space_and_staged_allowlist():
    hub = FakeHub()
    assert deploy_space("owner/agentic-forecaster", hub) == "https://huggingface.co/spaces/owner/agentic-forecaster"
    create = next(value for name, value in hub.calls if name == "create_repo")
    assert create["private"] is True
    assert create["space_hardware"] == "cpu-basic"
    assert create["space_sdk"] == "gradio"
    assert all(kwargs["repo_type"] == "space" for _, kwargs in hub.calls)
    assert [name for name, _ in hub.calls][-2:] == ["repo_info", "upload_folder"]

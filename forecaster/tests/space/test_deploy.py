import json
from pathlib import Path

import pytest
from huggingface_hub import SpaceInfo

from forecaster.space.deploy import APP_DIR, deploy_space, stage_bundle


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
    for name in ("results", "fresh"):
        exported = {p.relative_to(APP_DIR).as_posix() for p in (APP_DIR / name).rglob("*.json*")}
        assert exported and exported <= files
    with pytest.raises(FileExistsError):
        stage_bundle(bundle)


class FakeHub:
    def __init__(self, private=True):
        self.private = private
        self.calls = []

    def repo_info(self, **kwargs):
        self.calls.append(("repo_info", kwargs))
        return SpaceInfo(
            id="owner/agentic-forecaster",
            private=self.private,
            sdk="gradio",
            runtime={"stage": "RUNNING", "hardware": {"current": "cpu-basic", "requested": "cpu-basic"}},
        )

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


@pytest.mark.parametrize("current,requested", [("cpu-basic", "cpu-basic"), (None, "cpu-basic")])
def test_deploy_accepts_real_space_runtime_on_free_cpu(current, requested):
    hub = FakeHub()
    info = SpaceInfo(
        id="owner/agentic-forecaster",
        private=True,
        sdk="gradio",
        runtime={"stage": "RUNNING", "hardware": {"current": current, "requested": requested}},
    )
    hub.repo_info = lambda **kwargs: info
    assert deploy_space("owner/agentic-forecaster", hub).startswith("https://huggingface.co/spaces/")


@pytest.mark.parametrize("current,requested", [("cpu-upgrade", "cpu-basic"), ("cpu-basic", "t4-small")])
def test_deploy_refuses_paid_current_or_requested_hardware(current, requested):
    hub = FakeHub()
    info = SpaceInfo(
        id="owner/agentic-forecaster",
        private=True,
        sdk="gradio",
        runtime={"stage": "RUNNING", "hardware": {"current": current, "requested": requested}},
    )
    hub.repo_info = lambda **kwargs: info
    with pytest.raises(ValueError, match="paid"):
        deploy_space("owner/agentic-forecaster", hub)
    assert not hub.calls


def test_deploy_checks_runtime_when_info_omits_it():
    hub = FakeHub()
    info = SpaceInfo(id="owner/agentic-forecaster", private=True, sdk="gradio")
    hub.repo_info = lambda **kwargs: info
    hub.get_space_runtime = lambda **kwargs: (
        SpaceInfo(
            id=info.id, runtime={"stage": "RUNNING", "hardware": {"current": "cpu-basic", "requested": "cpu-basic"}}
        ).runtime
    )
    assert deploy_space(info.id, hub).startswith("https://huggingface.co/spaces/")


def test_deploy_refuses_unknown_hardware():
    hub = FakeHub()
    info = SpaceInfo(id="owner/agentic-forecaster", private=True, sdk="gradio", runtime={"stage": "STOPPED"})
    hub.repo_info = lambda **kwargs: info
    with pytest.raises(ValueError, match="hardware"):
        deploy_space(info.id, hub)
    assert not hub.calls


def test_deploy_refuses_existing_docker_space():
    hub = FakeHub()
    info = SpaceInfo(id="owner/agentic-forecaster", private=True, sdk="docker")
    hub.repo_info = lambda **kwargs: info
    with pytest.raises(ValueError, match="Gradio"):
        deploy_space(info.id, hub)
    assert not hub.calls

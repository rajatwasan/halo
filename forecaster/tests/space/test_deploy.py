import html
import json
from pathlib import Path

import pytest
from huggingface_hub import SpaceInfo

from forecaster.space.deploy import APP_DIR, deploy_space, stage_bundle


def test_staged_bundle_is_the_site_its_readme_and_the_trajectories(tmp_path):
    bundle = tmp_path / "bundle"
    stage_bundle(bundle)
    files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    trajectories = {
        p.relative_to(APP_DIR).as_posix() for p in (APP_DIR / "results").glob("*/trajectories_seed*.jsonl")
    }
    assert trajectories and files == {"index.html", "README.md"} | trajectories
    assert all(p.stat().st_size < 10_000_000 for p in bundle.rglob("*") if p.is_file())
    assert "sdk: static" in (bundle / "README.md").read_text()
    page = (bundle / "index.html").read_text()
    ledger = [json.loads(line) for line in (APP_DIR / "fresh" / "forecasts.jsonl").read_text().splitlines()]
    assert ledger and all(html.escape(r["title"]) in page for r in ledger)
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
            sdk="static",
        )

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))
        path = Path(kwargs["folder_path"])
        assert (path / "index.html").exists() and (path / "README.md").exists()


def test_deploy_refuses_public_space_before_any_upload_or_creation():
    hub = FakeHub(private=False)
    with pytest.raises(ValueError, match="public"):
        deploy_space("owner/agentic-forecaster", hub)
    assert [name for name, _ in hub.calls] == ["repo_info"]


def test_deploy_creates_a_private_static_space_and_uploads_the_bundle():
    hub = FakeHub()
    assert deploy_space("owner/agentic-forecaster", hub) == "https://huggingface.co/spaces/owner/agentic-forecaster"
    create = next(value for name, value in hub.calls if name == "create_repo")
    assert create["private"] is True
    assert create["space_sdk"] == "static"
    assert "space_hardware" not in create
    assert all(kwargs["repo_type"] == "space" for _, kwargs in hub.calls)
    assert [name for name, _ in hub.calls][-2:] == ["repo_info", "upload_folder"]


@pytest.mark.parametrize("sdk", ["gradio", "docker"])
def test_deploy_refuses_an_existing_space_that_runs_on_hardware(sdk):
    hub = FakeHub()
    info = SpaceInfo(id="owner/agentic-forecaster", private=True, sdk=sdk)
    hub.repo_info = lambda **kwargs: info
    with pytest.raises(ValueError, match="static"):
        deploy_space(info.id, hub)
    assert not hub.calls

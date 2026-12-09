"""Stage the dashboard and deploy it only to a private, free-CPU Hugging Face Space."""

import argparse
import logging
import os
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = APP_DIR.parent


def stage_bundle(destination: str | Path) -> Path:
    """Create a new standalone bundle with the app, its fixtures, exported results and fresh ledger, and the scoring
    contract."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copyfile(APP_DIR / name, destination / name)
    for source in [p for name in ("fixtures", "results", "fresh") for p in (APP_DIR / name).rglob("*")]:
        if source.is_file() and source.suffix in (".json", ".jsonl"):
            target = destination / source.relative_to(APP_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    (destination / "forecaster").mkdir()
    for name in ("__init__.py", "schema.py", "metrics.py"):
        shutil.copyfile(PACKAGE_DIR / name, destination / "forecaster" / name)
    return destination


def _require_private_cpu(info, api: HfApi, repo_id: str) -> None:
    if not info.private:
        raise ValueError("The target Space is public. Choose a private Space; visibility is never changed here.")
    if info.sdk != "gradio":
        raise ValueError("The target must be a Gradio Space. Choose another repository ID.")
    runtime = info.runtime or api.get_space_runtime(repo_id=repo_id)
    hardware = (runtime.hardware, runtime.requested_hardware)
    if not any(hardware):
        raise ValueError("The target Space hardware is unknown. Verify free cpu-basic hardware before deployment.")
    if any(value and value != "cpu-basic" for value in hardware):
        raise ValueError("The target Space uses paid hardware. Choose a free cpu-basic Space.")


def deploy_space(repo_id: str, api: HfApi) -> str:
    """Upload an allowlisted bundle to a private CPU Space; public or paid targets raise ValueError."""
    with suppress(RepositoryNotFoundError):
        _require_private_cpu(api.repo_info(repo_id=repo_id, repo_type="space"), api, repo_id)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=True,
        space_hardware="cpu-basic",
        exist_ok=True,
    )
    _require_private_cpu(api.repo_info(repo_id=repo_id, repo_type="space"), api, repo_id)
    with TemporaryDirectory(prefix="forecaster-space-") as temporary:
        bundle = stage_bundle(Path(temporary) / "bundle")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(bundle),
            commit_message="Add private fixture dashboard for Halo forecasting",
        )
    return f"https://huggingface.co/spaces/{repo_id}"


def cli(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--repo-id", help="Private Space ID, e.g. user/agentic-forecaster.")
    target.add_argument("--stage-only", type=Path, help="Write a new local bundle without network or credentials.")
    args = parser.parse_args(argv)
    if args.stage_only:
        return str(stage_bundle(args.stage_only))
    return deploy_space(args.repo_id, HfApi(token=os.environ["HF_TOKEN"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Space bundle: %s", cli())

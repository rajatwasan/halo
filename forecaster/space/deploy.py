"""Stage the static site and deploy it only to a private, static Hugging Face Space."""

import argparse
import logging
import os
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from forecaster.space.dashboard import APP_DIR
from forecaster.space.site import build_site

logger = logging.getLogger(__name__)


def stage_bundle(destination: str | Path) -> Path:
    """Create a new standalone bundle: the built site and the Space's README. Raises if ``destination`` exists."""
    destination = build_site(destination, APP_DIR / "results", APP_DIR / "fresh", APP_DIR / "README.md")
    shutil.copyfile(APP_DIR / "README.md", destination / "README.md")
    return destination


def _require_private_static(info) -> None:
    if not info.private:
        raise ValueError("The target Space is public. Choose a private Space; visibility is never changed here.")
    if info.sdk != "static":
        raise ValueError("The target must be a static Space, which runs on no hardware. Choose another repository ID.")


def deploy_space(repo_id: str, api: HfApi) -> str:
    """Upload the staged bundle to a private static Space; a public or non-static target raises ValueError."""
    with suppress(RepositoryNotFoundError):
        _require_private_static(api.repo_info(repo_id=repo_id, repo_type="space"))
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    _require_private_static(api.repo_info(repo_id=repo_id, repo_type="space"))
    with TemporaryDirectory(prefix="forecaster-space-") as temporary:
        bundle = stage_bundle(Path(temporary) / "bundle")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(bundle),
            commit_message="Update the forecaster site",
        )
    return f"https://huggingface.co/spaces/{repo_id}"


def cli(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--repo-id", help="Private static Space ID, e.g. user/agentic-forecaster.")
    target.add_argument("--stage-only", type=Path, help="Write a new local bundle without network or credentials.")
    args = parser.parse_args(argv)
    if args.stage_only:
        return str(stage_bundle(args.stage_only))
    return deploy_space(args.repo_id, HfApi(token=os.environ["HF_TOKEN"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Space bundle: %s", cli())

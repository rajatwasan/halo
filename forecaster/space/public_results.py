"""Copy one eval run into the Space's ``results/`` folder for publishing.

Summaries and scores are copied as they are; each ``read`` tool result is cut to a short excerpt so the Space
republishes no full news article.
"""

import argparse
import dataclasses
import json
import logging
import shutil
from pathlib import Path
from typing import get_args

from forecaster.schema import Trajectory, read_jsonl, write_jsonl
from forecaster.space.dashboard import APP_DIR, Role

logger = logging.getLogger(__name__)

READ_EXCERPT_CHARS = 400
CUT_NOTE = " [article text cut for publication; the url is in the search result]"


def trim_read_results(traj: Trajectory, limit: int = READ_EXCERPT_CHARS) -> Trajectory:
    """``traj`` with every ``read`` tool result longer than ``limit`` cut to ``limit`` characters plus a note."""
    messages = [
        {**m, "content": m["content"][:limit] + CUT_NOTE}
        if m.get("role") == "tool" and m.get("name") == "read" and len(m.get("content") or "") > limit
        else m
        for m in traj.messages
    ]
    return dataclasses.replace(traj, messages=messages)


def export_run(run_dir: str | Path, out_dir: str | Path, role: str) -> Path:
    """Write ``run_dir``'s summary (tagged with ``role``), trimmed trajectories and blend score to a new ``out_dir``."""
    if role not in get_args(Role):
        raise ValueError(f"role must be one of {get_args(Role)}, got {role!r}.")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    paths = sorted(run_dir.glob("trajectories_seed*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No trajectories_seed*.jsonl under {run_dir}.")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary["config"] |= {"role": role, "read_excerpt_chars": READ_EXCERPT_CHARS}
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for path in paths:
        write_jsonl(out_dir / path.name, [trim_read_results(t) for t in read_jsonl(path, Trajectory)])
    if (run_dir / "blend.json").exists():
        shutil.copyfile(run_dir / "blend.json", out_dir / "blend.json")
    return out_dir


def cli(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="Eval run directory holding summary.json and trajectories.")
    parser.add_argument("--name", required=True, help="Folder name under the Space's results/, shown as the run.")
    parser.add_argument("--role", required=True, choices=get_args(Role))
    args = parser.parse_args(argv)
    return export_run(args.run_dir, APP_DIR / "results" / args.name, args.role)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Exported to %s", cli())

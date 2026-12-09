"""Stage the public dataset: the question splits, the corpora with each document cut to what `read` serves, the SFT
rows the model was trained on, and the dataset card. Nothing is uploaded here.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

from forecaster.agent.prompt import READ_MAX_CHARS

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
HELD_OUT = ("val", "test")
SFT_FILES = ("sft.jsonl", "selected_trajectories.jsonl", "stats.json", "rl_excluded_ids.txt")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def stage(data: Path, sft: Path, card: Path, out: Path, text_chars: int = READ_MAX_CHARS) -> dict[str, int]:
    """Write the dataset under ``out`` and return its row counts.

    Raises ValueError, before writing, when an SFT row or a train question shares its question with a held-out
    split, or a corpus document belongs to a question outside its split.
    """
    questions = {split: _rows(data / "questions" / f"{split}.jsonl") for split in SPLITS}
    corpora = {split: _rows(data / "corpus" / f"{split}.jsonl") for split in SPLITS}
    ids = {split: {q["id"] for q in rows} for split, rows in questions.items()}
    held_out = set().union(*(ids[split] for split in HELD_OUT))
    trained = {row["question_id"] for row in _rows(sft / "sft.jsonl")} | ids["train"]
    if trained & held_out:
        raise ValueError(f"training data shares questions with the eval: {sorted(trained & held_out)[:5]}")
    for split, docs in corpora.items():
        strays = {doc["question_id"] for doc in docs} - ids[split]
        if strays:
            raise ValueError(f"the {split} corpus holds documents of questions outside it: {sorted(strays)[:5]}")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("questions", "corpus", "sft"):
        (out / folder).mkdir()
    for split in SPLITS:
        shutil.copyfile(data / "questions" / f"{split}.jsonl", out / "questions" / f"{split}.jsonl")
        with (out / "corpus" / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for doc in corpora[split]:
                f.write(json.dumps({**doc, "text": doc["text"][:text_chars]}, ensure_ascii=False) + "\n")
    for name in SFT_FILES:
        shutil.copyfile(sft / name, out / "sft" / name)
    shutil.copyfile(card, out / "README.md")
    counts = {f"questions/{split}": len(rows) for split, rows in questions.items()}
    counts |= {f"corpus/{split}": len(rows) for split, rows in corpora.items()}
    return counts | {"sft": len(_rows(sft / "sft.jsonl"))}


def cli(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="Directory holding questions/ and corpus/.")
    parser.add_argument("--sft", type=Path, required=True, help="Directory holding the SFT rows the model read.")
    parser.add_argument("--card", type=Path, default=Path("competition/dataset-card.md"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-chars", type=int, default=READ_MAX_CHARS, help="Characters kept of each document.")
    args = parser.parse_args(argv)
    return stage(args.data, args.sft, args.card, args.out, args.text_chars)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", json.dumps(cli()))

import json

import pytest

from forecaster.data.publish import SFT_FILES, stage


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def source(tmp_path):
    for split in ("train", "val", "test"):
        _write(tmp_path / "data/questions" / f"{split}.jsonl", [{"id": f"q-{split}", "title": "?"}])
        # U+2028 inside a string is not a row break.
        doc = {"question_id": f"q-{split}", "url": "https://example.org/a", "text": "\u2028" + "x" * 50}
        _write(tmp_path / "data/corpus" / f"{split}.jsonl", [doc])
    for name in SFT_FILES:
        _write(tmp_path / "sft" / name, [{"question_id": "q-train", "messages": []}])
    (tmp_path / "card.md").write_text("# Card\n")
    return tmp_path


def test_stage_cuts_documents_and_copies_the_training_rows(source):
    counts = stage(source / "data", source / "sft", source / "card.md", source / "out", text_chars=20)
    assert counts == {f"{kind}/{s}": 1 for kind in ("questions", "corpus") for s in ("train", "val", "test")} | {
        "sft": 1
    }
    doc = json.loads((source / "out/corpus/test.jsonl").read_text())
    assert doc == {"question_id": "q-test", "url": "https://example.org/a", "text": "\u2028" + "x" * 19}
    assert (source / "out/questions/val.jsonl").read_text() == (source / "data/questions/val.jsonl").read_text()
    assert (source / "out/sft/sft.jsonl").read_text() == (source / "sft/sft.jsonl").read_text()
    assert (source / "out/README.md").read_text() == "# Card\n"


@pytest.mark.parametrize("split", ["val", "test"])
def test_an_sft_row_on_a_held_out_question_stops_the_export(source, split):
    _write(source / "sft/sft.jsonl", [{"question_id": f"q-{split}", "messages": []}])
    with pytest.raises(ValueError, match="shares questions with the eval"):
        stage(source / "data", source / "sft", source / "card.md", source / "out")
    assert not (source / "out").exists()


def test_a_document_of_another_split_stops_the_export(source):
    _write(source / "data/corpus/train.jsonl", [{"question_id": "q-test", "url": "u", "text": "t"}])
    with pytest.raises(ValueError, match="train corpus"):
        stage(source / "data", source / "sft", source / "card.md", source / "out")

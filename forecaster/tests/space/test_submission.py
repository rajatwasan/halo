import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = Path(__file__).parents[1] / "fixtures" / "submission-template.json"


def _assert_template(actual, template, path=""):
    if path == "extra":
        assert all(isinstance(value, str) for value in actual.values())
    elif isinstance(template, dict):
        assert actual.keys() == template.keys(), path
        for key, value in template.items():
            _assert_template(actual[key], value, f"{path}.{key}".lstrip("."))
    elif template is None:
        assert actual is None or type(actual) in (float, int), path
    else:
        assert type(actual) is type(template), path


def test_submission_matches_organizer_template_fields_and_types():
    actual = yaml.safe_load((ROOT / "competition/submission.yaml").read_text())
    _assert_template(actual, json.loads(TEMPLATE.read_text()))
    assert actual["final_review"] is False
    assert actual["track"] == "ft-gemma"
    assert actual["partner_tracks"] == ["firecrawl", "white-circle", "nebius", "openrouter"]
    assert actual["finetune"]["generated_with"] == ["Nebius Token Factory: zai-org/GLM-5.4"]
    _, interpreter, script, *flags = actual["finetune"]["eval_command"].split()
    assert (interpreter, script) == ("bash", "forecaster/eval/reproduce.sh")
    assert flags == ["--no-final-nudge", "--no-thinking", "--max-tool-calls-per-turn", "2", "--max-tokens", "2048"]
    assert "--seeds 0 1 2" in (ROOT / script).read_text()
    assert actual["result"]["repeats"] == 3
    for point in [actual["result"], *actual["result"]["points"]]:
        assert 0 <= point["baseline"] <= 1 and 0 <= point["value"] <= 1
    assert actual["writeup"] == ""

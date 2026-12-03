import pickle
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch", reason="the RL entry point imports Halo's trainer, which imports only in the Halo image")

from trl import GRPOConfig

from forecaster.env.forecast_env import ForecastEnv
from forecaster.schema import write_jsonl
from forecaster.tests.conftest import FIXTURES
from forecaster.train.rl_entry import ENVIRONMENT_TYPE, register_forecast_environment
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.data.sources.loading import load_datasets
from halo.environments import registry
from halo.environments.registry import build_environment, resolve_environment
from halo.rewards.terms import WhiteCircleTerm

CONFIG = Path(__file__).parents[2] / "configs" / "rl-gemma4-forecaster.yaml"


@pytest.fixture
def isolated_registry():
    before = dict(registry._environment_registry)
    yield
    registry._environment_registry.clear()
    registry._environment_registry.update(before)


@pytest.fixture
def parsed_config(tmp_path):
    """The recipe as Halo's own parser reads it, which refuses any key no config class declares."""
    values = yaml.safe_load(CONFIG.read_text())
    # The parse runs on a host without a GPU, where TrainingArguments refuses the bf16 default.
    values.update(output_dir=str(tmp_path / "out"), use_cpu=True)
    path = tmp_path / "rl.yaml"
    path.write_text(yaml.safe_dump(values))
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    return parser.parse_yaml_file(str(path))


@pytest.fixture
def fixture_paths(tmp_path, questions):
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(questions_path, [q for q in questions if q.split == "train"])
    return {"questions_path": str(questions_path), "corpus_path": str(FIXTURES / "corpus.jsonl")}


def test_recipe_parses_under_halos_config_classes(parsed_config):
    args, env_config, async_config, grpo_config, model_config, _ = parsed_config
    assert env_config.environment_type == ENVIRONMENT_TYPE
    assert env_config.max_turns == 6
    assert grpo_config.num_generations == 8
    assert model_config.use_peft
    assert args.context_fields == ["id"]
    assert len(async_config.get_server_urls()) == 1


def test_recipe_prices_the_reward_as_designed(parsed_config):
    env_config = parsed_config[1]
    weights = {term.source: term.weight for term in env_config.reward_terms}
    assert weights == {"environment": 1.0, "whitecircle": 0.1}
    whitecircle = next(term for term in env_config.reward_terms if isinstance(term, WhiteCircleTerm))
    assert whitecircle.view.value == "final"
    kwargs = env_config.environment_kwargs
    assert kwargs["format_reward"] == 0.1
    assert kwargs["tool_success_reward"] == 0.0
    assert kwargs["tool_error_penalty"] == 0.02
    assert kwargs["k"] == 8


def test_recipe_builds_the_registered_environment(parsed_config, fixture_paths, isolated_registry):
    register_forecast_environment()
    env_config = parsed_config[1]
    env_config.environment_kwargs = {**env_config.environment_kwargs, **fixture_paths}
    env = build_environment(env_config.environment_type, env_config.to_env_config())
    assert isinstance(env, ForecastEnv)
    assert env.max_turns == 6
    assert env.tool_error_penalty == 0.02
    assert [term.source for term in env.reward_terms] == ["environment", "whitecircle"]
    # The run samples without a reasoning block, which the stock script holds the environment to before any load.
    assert not parsed_config[2].rollout_thinking
    env.reject_settings_without_thinking()


def test_registered_factory_reaches_a_ray_actor(fixture_paths, isolated_registry):
    register_forecast_environment()
    shipped = pickle.loads(pickle.dumps(resolve_environment(ENVIRONMENT_TYPE)))
    env = build_environment(shipped, fixture_paths)
    assert isinstance(env, ForecastEnv)


def test_recipe_dataset_columns_exist_in_a_questions_file(parsed_config, fixture_paths):
    args = parsed_config[0]
    ds = load_datasets(
        [fixture_paths["questions_path"]],
        None,
        None,
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
    )
    row = ds["train"][0]
    assert isinstance(row[args.prompt_field], str)
    assert [row[field] for field in args.context_fields] == ["pm-001"]

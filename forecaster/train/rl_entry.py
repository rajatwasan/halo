"""Environmental GRPO on the forecasting environment: registers it under ``forecast``, then runs Halo's stock
training script. Launch from the repository root: ``torchrun --nproc_per_node=1 -m forecaster.train.rl_entry <config>``."""

from forecaster.env.forecast_env import ForecastEnv
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main

ENVIRONMENT_TYPE = "forecast"


def register_forecast_environment() -> None:
    register_environment(ENVIRONMENT_TYPE, lambda env_config: ForecastEnv(**env_config))


if __name__ == "__main__":
    register_forecast_environment()
    with_distributed_teardown(main)()

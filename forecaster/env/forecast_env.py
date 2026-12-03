"""The Halo RL environment for forecasting: an episode answers one question over its date-guarded corpus and is
graded by the Brier score of its final probability."""

from functools import lru_cache
from typing import Any

from forecaster.agent.parse import parse_probability
from forecaster.agent.prompt import MAX_TURNS, SEARCH_K, SYSTEM_PROMPT, TOOLS, render_question
from forecaster.agent.tools import ToolError, read, search
from forecaster.env.corpus_file import CorpusFile
from forecaster.env.reward import brier_reward
from forecaster.metrics import brier
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Question, read_jsonl
from halo.config_validation import require_finite, require_int
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter

# The dataset column, listed in the run's ``context_fields``, that names a row's question.
QUESTION_ID_FIELD = "id"
# Splits scored by the eval: a rollout on one would train on the test set.
HELD_OUT_SPLITS = ("test", "fresh")
# Questions whose BM25 index one environment instance keeps built at a time.
INDEX_CACHE_SIZE = 256
_QUESTION_ID_KEY = "question_id"
_PROBABILITY_KEY = "forecast_probability"
_BRIER_KEY = "forecast_brier"


class ForecastEnv(NativeToolUseEnvironment):
    """``search`` and ``read`` over the question's corpus, cut off at its forecast date; the episode ends on the first
    turn without a tool call, whose ``<probability>`` tag is the forecast."""

    DEFAULT_MAX_TURNS = MAX_TURNS
    # Unpaid, so a search is worth only what it adds to the forecast.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    SHAPING_COMPONENTS = ("format",)
    # Halo's text asks only for a tool call, which a cut-off closing forecast cannot follow.
    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before you made a tool call or gave your answer, so nothing was recorded. "
        "Make your tool call now, or give your final answer."
    )

    def __init__(
        self,
        questions_path: str,
        corpus_path: str,
        k: int = SEARCH_K,
        format_reward: float = 0.0,
        **kwargs,
    ):
        """``questions_path`` and ``corpus_path`` are ``Question`` and ``Doc`` JSONL files; ``k`` is the hits a search
        returns; ``format_reward`` is paid to an episode whose final answer parses. Raises ``ValueError`` on a
        held-out or unresolved question."""
        super().__init__(tool_registry=self._build_tools(), system_prompt=SYSTEM_PROMPT, **kwargs)
        owner = type(self).__name__
        require_int(owner, ge=1, k=k)
        require_finite(owner, ge=0, format_reward=format_reward)
        self.k = k
        self.format_reward = format_reward
        self._questions = {q.id: q for q in read_jsonl(questions_path, Question)}
        held_out = sorted(q.id for q in self._questions.values() if q.split in HELD_OUT_SPLITS)
        if held_out:
            raise ValueError(
                f"{owner}: questions_path holds {len(held_out)} held-out question(s) of the {HELD_OUT_SPLITS} splits "
                f"(first: {held_out[0]!r}), which the eval scores. Pass a file of train or val questions only."
            )
        unresolved = sorted(q.id for q in self._questions.values() if q.outcome not in (0, 1))
        if unresolved:
            raise ValueError(
                f"{owner}: {len(unresolved)} question(s) in questions_path have no 0/1 outcome to grade against "
                f"(first: {unresolved[0]!r}). Drop them from the file."
            )
        self._corpus = CorpusFile(corpus_path)
        self.corpus_index = lru_cache(maxsize=INDEX_CACHE_SIZE)(self._build_index)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        probability = trajectory.info.get(_PROBABILITY_KEY)
        metrics["outcome/format_valid"] = float(probability is not None)
        if probability is not None:
            metrics["outcome/probability"] = probability
            metrics["outcome/sharpness"] = abs(probability - 0.5)
            metrics["outcome/brier"] = trajectory.info[_BRIER_KEY]
        return metrics

    def _build_tools(self) -> NativeToolRegistry:
        """The shared ``TOOLS`` schema bound to this environment's handlers, so the engine is offered exactly what the
        eval loop offers."""
        handlers = {"search": self._search, "read": self._read}
        registry = NativeToolRegistry()
        for schema in TOOLS:
            function = schema["function"]
            parameters = function["parameters"]
            registry.register(
                NativeTool(
                    name=function["name"],
                    description=function["description"],
                    parameters=[
                        ToolParameter(
                            name=name,
                            type=spec["type"],
                            description=spec["description"],
                            required=name in parameters["required"],
                        )
                        for name, spec in parameters["properties"].items()
                    ],
                    handler=handlers[function["name"]],
                )
            )
        return registry

    def _search(self, query: str) -> str:
        return search(self._episode_index(), query, self.k)

    def _read(self, url: str) -> str:
        try:
            return read(self._episode_index(), url)
        except ToolError as e:
            # A refusal, not a broken tool: priced as a tool error and returned to any read budget, and the turn that
            # invented the url is never reinforced.
            self._uncount_tool_call(self.active_trajectory(), "read")
            raise ToolCallRefused(str(e)) from None

    def _episode_index(self) -> CorpusIndex:
        return self.corpus_index(self.active_trajectory().info[_QUESTION_ID_KEY])

    def _build_index(self, question_id: str) -> CorpusIndex:
        return CorpusIndex(self._corpus.docs(question_id), cutoff=self._questions[question_id].forecast_date)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """The task turn is rendered here from the question record, whatever text the row's prompt column holds, so
        training reads the prompt the eval reads."""
        question_id = (context or {}).get(QUESTION_ID_FIELD)
        question = self._questions.get(question_id)
        if question is None:
            raise ValueError(
                f"{type(self).__name__}: the row's {QUESTION_ID_FIELD!r} cell is {question_id!r}, which names no "
                f"question in questions_path. List {QUESTION_ID_FIELD!r} in context_fields and point dataset and "
                f"questions_path at the same file."
            )
        # Built before the first turn, so a corpus that cannot be read fails the reset.
        self.corpus_index(question.id)
        trajectory = super()._reset_single(render_question(question), context)
        trajectory.info[_QUESTION_ID_KEY] = question.id
        return trajectory

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        """Only a closing turn that states a probability is an answer, so an external scorer credits no other text."""
        answer = super()._final_answer(trajectory)
        return answer if parse_probability(answer) is not None else None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        outcome = self._questions[trajectory.info[_QUESTION_ID_KEY]].outcome
        probability = parse_probability(self._final_answer(trajectory))
        if probability is None:
            return EpisodeGrade(0.0, {"format": 0.0})
        trajectory.info[_PROBABILITY_KEY] = probability
        trajectory.info[_BRIER_KEY] = brier(probability, outcome)
        return EpisodeGrade(brier_reward(probability, outcome), {"format": self.format_reward})

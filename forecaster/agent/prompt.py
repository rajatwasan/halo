"""The agent's system prompt, tool schemas and question rendering, shared by SFT, RL, eval and live forecasting."""

from forecaster.schema import Question

MAX_TURNS = 6
SEARCH_K = 8
READ_MAX_CHARS = 12_000
SNIPPET_CHARS = 500

SYSTEM_PROMPT = """You are a careful forecaster. You are given a yes/no question about a future event and today's \
date. Estimate the probability that it resolves YES.

You can use two tools:
- search(query): search news published before today. Returns titles, urls, dates and snippets.
- read(url): read the full text of one search result.

Use them to gather evidence: base rates, the current state of affairs, scheduled events and expert or market \
expectations. You only know what happened before today; do not assume anything about later events.

When you are done, give a short summary of the key evidence and your reasoning, then your final answer on its \
own line as <probability>0.xx</probability>, a number between 0 and 1."""

# Sent as a user turn before the last allowed request, which refuses tools, so an agent that would keep searching an
# empty corpus still answers.
FINAL_TURN_PROMPT = (
    "You have no tool calls left. Give your final answer now: a short summary of the evidence and your reasoning, "
    "then <probability>0.xx</probability>."
)

# The no-search ablation: the same task and answer format with no tools, so the gap measures what search adds.
NO_SEARCH_SYSTEM_PROMPT = """You are a careful forecaster. You are given a yes/no question about a future event and \
today's date. Estimate the probability that it resolves YES, using only what you already know. You only know what \
happened before today; do not assume anything about later events.

Give a short summary of your reasoning, then your final answer on its own line as \
<probability>0.xx</probability>, a number between 0 and 1."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search news articles published before today's date.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search keywords."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the full text of an article returned by search.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "The url of a search result."}},
                "required": ["url"],
            },
        },
    },
]


def render_question(q: Question) -> str:
    """The user turn for ``q``: never the outcome or the market price.

    The closing day shown is the scheduled one: the day an early resolution closed the market would give away
    when the event happened.
    """
    closes = q.scheduled_close_date or q.close_date
    return (
        f"Today's date: {q.forecast_date.isoformat()}\n\n"
        f"Question: {q.title}\n\n"
        f"Resolution criteria: {q.criteria}\n\n"
        f"The question closes on {closes.isoformat()}."
    )

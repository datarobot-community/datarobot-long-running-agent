"""A datarobot-agent-application LangGraph agent's graph, run as is by this repo.

``graph_factory(parts)`` compiles the pasted graph with ``parts.checkpointer``. The agent's code is
pasted where marked below.
"""

from core.graph import GraphParts


# datarobot_genai.core.agents.make_system_prompt: this repo doesn't depend on datarobot_genai.
def make_system_prompt(suffix: str = "", *, prefix: str | None = None) -> str:
    default_prefix = (
        "You are a helpful AI assistant, collaborating with other assistants."
        " Use the provided tools to progress towards answering the question."
        " If you are unable to fully answer, that's OK, another assistant with different tools "
        " will help where you left off. Execute what you can to make progress."
    )
    head = prefix if prefix is not None else default_prefix
    return head + "\n" + suffix if suffix else head


# The agent's code, pasted from agent/agent/myagent.py.


def graph_factory(parts: GraphParts):
    # The pasted graph applies no approval gates, so gated tools (True or a config) stay out rather than run unreviewed.
    tools = [t for t in parts.tools if (parts.interrupt_on or {}).get(t.name) in (None, False)]
    # The recursion limit datarobot-genai ran the graph with, in place of the runner's default (9,999).
    return (
        pasted_graph_factory(parts.model, tools, middleware=parts.middleware)
        .compile(checkpointer=parts.checkpointer)
        .with_config({"recursion_limit": 150})
    )

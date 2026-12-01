"""The agent's graph: ``graph_factory(parts)`` returns the compiled graph the server runs.

``parts`` (``core.graph.GraphParts``) holds what the host has assembled: the model, your
``prompt.md``, tools, skills and subagents merged with the plugins', the middleware, the
filesystem and the checkpointer. This template passes all of it to ``create_deep_agent``.

To run your own LangGraph graph instead, return it compiled with ``parts.checkpointer``::

    def graph_factory(parts):
        builder = StateGraph(MessagesState)
        ...  # your nodes, e.g. a model node over parts.model.bind_tools(parts.tools)
        return builder.compile(checkpointer=parts.checkpointer)

A custom graph applies only the parts it uses. ``parts.middleware`` (guardrails, run limits,
credentials) and ``parts.interrupt_on`` (approval gates, e.g. ``send_message``'s) do nothing
unless your graph runs them, so a gated tool bound straight to a ``ToolNode`` runs unreviewed.

The server checks the result at startup. See docs/guides/customizing.md, "The graph".
"""

from __future__ import annotations

from deepagents import create_deep_agent

from core.graph import GraphParts


def graph_factory(parts: GraphParts):
    return create_deep_agent(
        model=parts.model,
        tools=parts.tools,
        system_prompt=parts.system_prompt,
        middleware=parts.middleware,
        subagents=parts.subagents or None,
        interrupt_on=parts.interrupt_on,
        skills=parts.skills,
        backend=parts.backend,
        permissions=parts.permissions,
        context_schema=parts.context_schema,
        checkpointer=parts.checkpointer,
        name=parts.name,
    )

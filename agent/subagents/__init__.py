"""The agent's subagents: one module per subagent, collected by ``backend.loader.load_profile``
and merged with plugin subagents (a name defined twice is an error). None ship by default.

Each module defines ``SUBAGENT``, a deepagents ``SubAgent`` dict, e.g. ``subagents/researcher.py``::

    from ..tools.get_current_time import get_current_time

    SUBAGENT = {
        "name": "researcher",
        "description": "Researches a question in depth and returns a short answer.",
        "system_prompt": "You are a careful researcher. ...",
        "tools": [get_current_time],
    }

``tools`` may also name tools (str): the agent's own or a plugin's, without importing the
plugin. List them for least privilege: a spec without ``tools`` gets every main-agent tool.
Built-ins (filesystem, todos) come from middleware and aren't listed. ::

    SUBAGENT = {
        "name": "explorer",
        "description": "Clones a repository and answers questions about its code.",
        "system_prompt": "You explore code under /repos/. ...",
        # clone_repo comes from the git_repos plugin: with it disabled, startup fails.
        "tools": ["get_current_time", "clone_repo"],
    }
"""

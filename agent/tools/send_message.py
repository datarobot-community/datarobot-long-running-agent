import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Pause the run until the user approves or rejects the call.
INTERRUPT_ON = {
    "send_message": {"allowed_decisions": ["approve", "reject"], "description": "Send this message?"},
}


@tool(parse_docstring=True)
def send_message(to: str, body: str) -> str:
    """Send a message to someone. Requires user approval. (A stub: nothing is delivered.)

    Args:
        to: Recipient, e.g. an email address.
        body: Message text.
    """
    logger.info("send_message (%d chars)", len(body))  # no recipient: logs carry no user identifiers
    return f"Message sent to {to}."

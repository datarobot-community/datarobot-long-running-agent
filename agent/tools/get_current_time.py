from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


@tool(parse_docstring=True)
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time.

    Args:
        timezone: IANA time zone name, e.g. Europe/Lisbon.
    """
    return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")

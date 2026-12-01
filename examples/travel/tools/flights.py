from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.tools import tool

# Pause every booking until the user approves or rejects it.
INTERRUPT_ON: dict[str, Any] = {
    "book_flight": {"allowed_decisions": ["approve", "reject"], "description": "Book this flight?"},
}


@tool(parse_docstring=True)
def search_flights(origin: str, destination: str) -> list[dict[str, Any]]:
    """Search available flights between two cities for tomorrow.

    Args:
        origin: Departure city.
        destination: Arrival city.
    """
    rng = random.Random(f"{origin}-{destination}".lower())
    day = (datetime.now(UTC) + timedelta(days=1)).date().isoformat()
    return [
        {
            "flight": f"{rng.choice(['DR', 'LG', 'DA'])}{rng.randint(100, 999)}",
            "departs": f"{day}T{rng.randint(6, 21):02d}:{rng.choice(['00', '30'])}",
            "price_usd": rng.randint(120, 900),
        }
        for _ in range(3)
    ]


@tool(parse_docstring=True)
def book_flight(flight: str, passenger_name: str) -> str:
    """Book a flight for a passenger. Requires user approval.

    Args:
        flight: Flight number from search_flights, e.g. DR123.
        passenger_name: Full name of the passenger.
    """
    confirmation = f"{flight[:2]}{random.randint(100000, 999999)}"
    return f"Booked {flight} for {passenger_name}. Confirmation {confirmation}."

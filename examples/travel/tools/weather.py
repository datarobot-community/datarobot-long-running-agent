import random

from langchain_core.tools import tool


@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: City name.
    """
    rng = random.Random(city.lower())
    return f"{rng.choice(['Sunny', 'Cloudy', 'Rainy', 'Windy'])}, {rng.randint(5, 30)}°C in {city}"

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    polymarket_market_slug: str
    tick_seconds: float
    gemini_api_key: str | None


def load() -> Config:
    load_dotenv()
    slug = os.environ.get("POLYMARKET_MARKET_SLUG", "").strip()
    if not slug:
        raise RuntimeError(
            "POLYMARKET_MARKET_SLUG is not set. Copy .env.example to .env and fill it in."
        )
    tick = float(os.environ.get("TICK_SECONDS", "5"))
    gemini = os.environ.get("GEMINI_API_KEY") or None
    return Config(polymarket_market_slug=slug, tick_seconds=tick, gemini_api_key=gemini)

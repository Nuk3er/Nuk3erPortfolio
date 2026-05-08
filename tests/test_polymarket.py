import json
import os

import httpx
import pytest

from src.data.polymarket import fetch_book, resolve_market


class _RouteTransport(httpx.AsyncBaseTransport):
    def __init__(self, routes):
        self._routes = routes

    async def handle_async_request(self, request):
        for path, payload in self._routes.items():
            if request.url.path == path:
                return httpx.Response(200, content=json.dumps(payload).encode())
        return httpx.Response(404)


async def test_resolve_market_shape_offline():
    transport = _RouteTransport(
        {
            "/markets": [
                {
                    "question": "Will ETH be above $3500 on Friday?",
                    "outcomes": json.dumps(["Yes", "No"]),
                    "clobTokenIds": json.dumps(["111", "222"]),
                }
            ]
        }
    )
    async with httpx.AsyncClient(
        transport=transport, base_url="https://gamma-api.polymarket.com"
    ) as client:
        m = await resolve_market(client, "some-slug")
    assert m.outcomes == ["Yes", "No"]
    assert m.token_ids == ["111", "222"]
    assert "ETH" in m.question


async def test_fetch_book_shape_offline():
    transport = _RouteTransport(
        {
            "/book": {
                "bids": [{"price": "0.42", "size": "100"}, {"price": "0.43", "size": "50"}],
                "asks": [{"price": "0.45", "size": "75"}],
            }
        }
    )
    async with httpx.AsyncClient(
        transport=transport, base_url="https://clob.polymarket.com"
    ) as client:
        out = await fetch_book(client, "111")
    assert out["best_bid"] == 0.43
    assert out["best_ask"] == 0.45
    assert out["mid"] == pytest.approx(0.44)
    assert out["depth"] == {"bids": 2, "asks": 1}


@pytest.mark.live
async def test_resolve_market_live():
    slug = os.environ.get("POLYMARKET_MARKET_SLUG")
    if not slug:
        pytest.skip("POLYMARKET_MARKET_SLUG not set")
    async with httpx.AsyncClient(timeout=10.0) as client:
        m = await resolve_market(client, slug)
    assert len(m.token_ids) >= 2

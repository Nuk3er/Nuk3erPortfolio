import httpx
import pytest

from src.data.eth_spot import fetch_eth_spot


class _StubTransport(httpx.AsyncBaseTransport):
    def __init__(self, payload):
        self._payload = payload

    async def handle_async_request(self, request):
        import json
        return httpx.Response(200, content=json.dumps(self._payload).encode())


async def test_fetch_eth_spot_shape_offline():
    transport = _StubTransport(
        {"symbol": "ETHUSDT", "bidPrice": "3500.00", "askPrice": "3500.50"}
    )
    async with httpx.AsyncClient(transport=transport) as client:
        out = await fetch_eth_spot(client)
    assert out["source"] == "binance"
    assert out["symbol"] == "ETHUSDT"
    assert out["bid"] == 3500.0
    assert out["ask"] == 3500.5
    assert out["mid"] == 3500.25
    assert isinstance(out["ts"], float)


@pytest.mark.live
async def test_fetch_eth_spot_live():
    async with httpx.AsyncClient(timeout=10.0) as client:
        out = await fetch_eth_spot(client)
    assert out["bid"] > 0
    assert out["ask"] >= out["bid"]
    assert out["mid"] > 0

"""Tests for the explicitly started Alpaca paper monitor."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest

from app_credentials import CredentialStore, get_or_create_user_id
from cryptography.fernet import Fernet
from agent import paper_trader


def test_symbols_are_normalized_and_reject_duplicates_or_invalid_values() -> None:
    assert paper_trader.parse_symbols(" spy, aapl ") == ["SPY", "AAPL"]
    with pytest.raises(ValueError, match="unique"):
        paper_trader.parse_symbols("SPY, spy")
    with pytest.raises(ValueError, match="only letters"):
        paper_trader.parse_symbols("SPY,../secret")


def test_regular_market_session_uses_weekday_eastern_hours() -> None:
    eastern = ZoneInfo("America/New_York")
    assert not paper_trader.is_regular_market_session(datetime(2026, 12, 18, 9, 29, tzinfo=eastern))
    assert paper_trader.is_regular_market_session(datetime(2026, 12, 18, 9, 30, tzinfo=eastern))
    assert not paper_trader.is_regular_market_session(datetime(2026, 12, 18, 16, 0, tzinfo=eastern))
    assert not paper_trader.is_regular_market_session(datetime(2026, 12, 19, 12, 0, tzinfo=eastern))


def test_moving_average_signal_only_triggers_on_crossovers() -> None:
    assert paper_trader.moving_average_signal([10.0] * 21) is None
    assert paper_trader.moving_average_signal([10.0] * 20 + [20.0]) == "buy"
    assert paper_trader.moving_average_signal([10.0] * 20 + [1.0]) == "sell"
    assert paper_trader.moving_average_signal([10.0] * 20) is None


def test_trend_momentum_strategy_requires_confirmed_trend_and_can_stop_out() -> None:
    closes = [10 + 0.012 * index + 0.10 * math.sin(index * 1.7) for index in range(50)]
    bars = [{"c": close, "v": 100} for close in closes]
    assert paper_trader.trend_momentum_signal(bars) == "buy"
    assert paper_trader.trend_momentum_signal(
        bars,
        {"avg_entry_price": "10.00", "current_price": "9.69"},
    ) == "sell"


def test_order_payload_is_paper_market_order_and_only_sells_existing_long() -> None:
    buy = paper_trader._order_payload("SPY", "buy", "2026-12-15T10:00:00Z", 100, None)
    assert buy["notional"] == 100
    assert buy["side"] == "buy"
    assert buy["time_in_force"] == "day"
    assert buy["client_order_id"].startswith("nova-")

    sell = paper_trader._order_payload(
        "SPY",
        "sell",
        "2026-12-15T10:01:00Z",
        100,
        {"qty": "0.5"},
    )
    assert sell["qty"] == "0.5"
    assert "notional" not in sell
    with pytest.raises(ValueError, match="existing long position"):
        paper_trader._order_payload("SPY", "sell", "t", 100, None)


def test_worker_start_and_stop_are_explicit_and_never_pass_api_keys_to_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_id, _ = get_or_create_user_id(None)
    monkeypatch.setattr(paper_trader, "APP_DATA_DIR", tmp_path)
    captured: dict[str, object] = {}

    def fake_popen(*args: object, **kwargs: object) -> SimpleNamespace:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(paper_trader.subprocess, "Popen", fake_popen)
    pid = paper_trader.start_worker(
        user_id,
        ["SPY"],
        100,
        50,
        consent_confirmed=True,
    )

    assert pid == 12345
    process_env = captured["kwargs"]["env"]
    assert "ALPACA_API_KEY" not in process_env
    assert "ALPACA_SECRET_KEY" not in process_env
    assert process_env["NOVA_BROWSER_ID"] == user_id

    config_path, _, _ = paper_trader.user_file_paths(user_id)
    assert paper_trader.read_json(config_path)["active"] is True
    paper_trader.request_worker_stop(user_id)
    assert paper_trader.read_json(config_path)["active"] is False


def test_worker_start_requires_explicit_paper_consent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    user_id, _ = get_or_create_user_id(None)
    monkeypatch.setattr(paper_trader, "APP_DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="Explicit user consent"):
        paper_trader.start_worker(user_id, ["SPY"], 100, 50, consent_confirmed=False)


def test_worker_rejects_config_without_paper_consent(tmp_path: Path) -> None:
    user_id, _ = get_or_create_user_id(None)
    config_path = tmp_path / "config.json"
    status_path = tmp_path / "status.json"
    paper_trader.write_json(
        config_path,
        {"active": True, "mode": "paper", "consent_confirmed": False},
    )

    paper_trader.run_worker(user_id, config_path, status_path)

    assert paper_trader.read_json(config_path)["active"] is False
    assert "explicit paper-trading consent" in paper_trader.read_json(status_path)["message"]


def test_worker_halts_before_market_access_when_daily_loss_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(paper_trader, "is_regular_market_session", lambda _: True)
    user_id, _ = get_or_create_user_id(None)
    monkeypatch.setattr(paper_trader, "APP_DATA_DIR", tmp_path)
    encryption_key = Fernet.generate_key()
    monkeypatch.setenv("CREDENTIAL_STORE_KEY", encryption_key.decode("ascii"))
    store = CredentialStore(tmp_path / "credentials.sqlite3", encryption_key)
    store.save(user_id, "alpaca_api_key", "test-paper-key")
    store.save(user_id, "alpaca_secret_key", "test-paper-secret")

    config_path = tmp_path / "config.json"
    status_path = tmp_path / "status.json"
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    paper_trader.write_json(
        config_path,
        {
            "active": True,
            "mode": "paper",
            "consent_confirmed": True,
            "symbols": ["SPY"],
            "max_order_notional": 100,
            "max_daily_loss": 50,
        },
    )
    paper_trader.write_json(
        status_path,
        {"market_date": today, "starting_equity": 1000},
    )
    observed_states: list[str] = []

    class FakeClient:
        def account(self) -> dict[str, str]:
            return {"equity": "900"}

        def clock(self) -> dict[str, bool]:
            raise AssertionError("Market data must not be queried after a risk halt.")

        def close(self) -> None:
            pass

    def stop_after_halt(_: int) -> None:
        status = paper_trader.read_json(status_path)
        observed_states.append(status["state"])
        config = paper_trader.read_json(config_path)
        config["active"] = False
        paper_trader.write_json(config_path, config)

    monkeypatch.setattr(paper_trader.time, "sleep", stop_after_halt)
    paper_trader.run_worker(user_id, config_path, status_path, client=FakeClient())

    assert observed_states == ["risk_halt"]
    assert paper_trader.read_json(status_path)["state"] == "stopped"


def test_worker_submits_only_capped_paper_order_on_bullish_cross(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(paper_trader, "is_regular_market_session", lambda _: True)
    user_id, _ = get_or_create_user_id(None)
    monkeypatch.setattr(paper_trader, "APP_DATA_DIR", tmp_path)
    encryption_key = Fernet.generate_key()
    monkeypatch.setenv("CREDENTIAL_STORE_KEY", encryption_key.decode("ascii"))
    store = CredentialStore(tmp_path / "credentials.sqlite3", encryption_key)
    store.save(user_id, "alpaca_api_key", "test-paper-key")
    store.save(user_id, "alpaca_secret_key", "test-paper-secret")

    config_path = tmp_path / "config.json"
    status_path = tmp_path / "status.json"
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    paper_trader.write_json(
        config_path,
        {
            "active": True,
            "mode": "paper",
            "consent_confirmed": True,
            "symbols": ["SPY"],
            "max_order_notional": 75,
            "max_daily_loss": 50,
        },
    )
    paper_trader.write_json(
        status_path,
        {"market_date": today, "starting_equity": 1000},
    )

    class FakeClient:
        def __init__(self) -> None:
            self.submitted_orders: list[dict[str, object]] = []

        def account(self) -> dict[str, str]:
            return {"equity": "1000"}

        def clock(self) -> dict[str, bool]:
            return {"is_open": True}

        def bars(self, symbol: str) -> list[dict[str, object]]:
            timestamp = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
            closes = [10 + 0.012 * index + 0.10 * math.sin(index * 1.7) for index in range(50)]
            return [{"c": close, "t": timestamp, "v": 100} for close in closes]

        def position(self, symbol: str) -> None:
            return None

        def submit_order(self, payload: dict[str, object]) -> dict[str, str]:
            self.submitted_orders.append(payload)
            return {"id": "paper-order-id"}

        def close(self) -> None:
            pass

    fake_client = FakeClient()

    def stop_after_order(_: int) -> None:
        config = paper_trader.read_json(config_path)
        config["active"] = False
        paper_trader.write_json(config_path, config)

    monkeypatch.setattr(paper_trader.time, "sleep", stop_after_order)
    paper_trader.run_worker(user_id, config_path, status_path, client=fake_client)

    assert len(fake_client.submitted_orders) == 1
    order = fake_client.submitted_orders[0]
    assert order["symbol"] == "SPY"
    assert order["side"] == "buy"
    assert order["type"] == "market"
    assert order["time_in_force"] == "day"
    assert order["notional"] == 75.0
    assert str(order["client_order_id"]).startswith("nova-")


def test_market_data_client_uses_fixed_alpaca_hosts_and_auth_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v2/clock":
            return httpx.Response(200, json={"is_open": False})
        if request.url.path == "/v2/stocks/SPY/bars":
            return httpx.Response(200, json={"bars": []})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = paper_trader.AlpacaPaperClient(
        "paper-key",
        "paper-secret",
        transport=transport,
    )
    try:
        assert client.clock()["is_open"] is False
        assert client.bars("SPY") == []
    finally:
        client.close()

    assert {str(request.url.host) for request in seen} == {
        "paper-api.alpaca.markets",
        "data.alpaca.markets",
    }
    assert all(request.headers["APCA-API-KEY-ID"] == "paper-key" for request in seen)

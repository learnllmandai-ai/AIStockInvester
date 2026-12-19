"""Opt-in, paper-only trend/momentum worker for US equities."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from app_credentials import CredentialStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DATA_DIR = PROJECT_ROOT / "app_data"
TRADING_API_URL = "https://paper-api.alpaca.markets"
MARKET_DATA_URL = "https://data.alpaca.markets"
POLL_SECONDS = 15
BAR_TIMEFRAME = "1Min"
BAR_SECONDS = 60
STOP_LOSS_PERCENT = 0.03
MARKET_TIMEZONE = ZoneInfo("America/New_York")
MARKET_OPEN_MINUTE = 9 * 60 + 30
MARKET_CLOSE_MINUTE = 16 * 60
# A fixed, diversified liquid universe keeps the monitor responsive and within
# Alpaca's market-data limits. It is intentionally not user-editable from the UI.
DEFAULT_SYMBOLS = [
    "SPY",
    "QQQ",
    "IWM",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
]
MAX_SYMBOLS = len(DEFAULT_SYMBOLS)
_SYMBOL_PATTERN = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")


def is_regular_market_session(moment: datetime | None = None) -> bool:
    """Return whether the regular U.S. equity session is currently open by ET."""
    eastern = (moment or datetime.now(timezone.utc)).astimezone(MARKET_TIMEZONE)
    if eastern.weekday() >= 5:
        return False
    current_minute = eastern.hour * 60 + eastern.minute
    return MARKET_OPEN_MINUTE <= current_minute < MARKET_CLOSE_MINUTE


def parse_symbols(raw_symbols: str) -> list[str]:
    """Validate and normalize a comma-separated list of US equity symbols."""
    symbols = [symbol.strip().upper() for symbol in raw_symbols.split(",") if symbol.strip()]
    if not symbols or len(symbols) > MAX_SYMBOLS:
        raise ValueError(f"Enter between 1 and {MAX_SYMBOLS} symbols.")
    if any(not _SYMBOL_PATTERN.fullmatch(symbol) for symbol in symbols):
        raise ValueError("Symbols may contain only letters, numbers, periods, and hyphens.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Symbols must be unique.")
    return symbols


def moving_average_signal(closes: list[float]) -> str | None:
    """Return a buy/sell signal only when the 5/20-bar averages cross."""
    if len(closes) < 21 or not all(math.isfinite(value) and value > 0 for value in closes[-21:]):
        return None

    previous_fast = sum(closes[-6:-1]) / 5
    previous_slow = sum(closes[-21:-1]) / 20
    current_fast = sum(closes[-5:]) / 5
    current_slow = sum(closes[-20:]) / 20

    if previous_fast <= previous_slow and current_fast > current_slow:
        return "buy"
    if previous_fast >= previous_slow and current_fast < current_slow:
        return "sell"
    return None


def _ema(values: list[float], period: int) -> float | None:
    """Calculate the latest exponential moving average."""
    if len(values) < period or not all(math.isfinite(value) and value > 0 for value in values):
        return None
    average = sum(values[:period]) / period
    multiplier = 2 / (period + 1)
    for value in values[period:]:
        average = (value - average) * multiplier + average
    return average


def _rsi(values: list[float], period: int = 14) -> float | None:
    """Calculate the latest Wilder-style relative strength index."""
    if len(values) <= period or not all(math.isfinite(value) and value > 0 for value in values):
        return None
    changes = [current - previous for previous, current in zip(values, values[1:])]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = sum(gains[:period]) / period
    average_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:]):
        average_gain = ((average_gain * (period - 1)) + gain) / period
        average_loss = ((average_loss * (period - 1)) + loss) / period
    if average_loss == 0:
        return 100.0
    relative_strength = average_gain / average_loss
    return 100 - (100 / (1 + relative_strength))


def trend_momentum_signal(
    bars: list[dict[str, Any]],
    position: dict[str, Any] | None = None,
) -> str | None:
    """Return a selective long-only signal using trend, RSI, volume, and a stop.

    Entries require a bullish 12/26 EMA relationship, price above the 50 EMA,
    RSI between 52 and 70, and above-average volume. Exits happen on a broken
    trend, weak momentum, or a 3% stop from the recorded average entry price.
    """
    if len(bars) < 50:
        return None
    try:
        closes = [float(bar["c"]) for bar in bars]
        volumes = [float(bar.get("v", 0)) for bar in bars]
        current_price = closes[-1]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) and value > 0 for value in closes):
        return None

    fast = _ema(closes, 12)
    slow = _ema(closes, 26)
    regime = _ema(closes, 50)
    momentum = _rsi(closes, 14)
    if fast is None or slow is None or regime is None or momentum is None:
        return None

    if position is not None:
        try:
            average_entry = float(position["avg_entry_price"])
            live_price = float(position.get("current_price", current_price))
        except (KeyError, TypeError, ValueError):
            return None
        if live_price <= average_entry * (1 - STOP_LOSS_PERCENT):
            return "sell"
        if fast < slow or current_price < regime or momentum < 42:
            return "sell"
        return None

    average_volume = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else 0
    volume_confirmed = not average_volume or volumes[-1] >= average_volume
    if fast > slow and current_price > regime and 52 <= momentum <= 70 and volume_confirmed:
        return "buy"
    return None


def make_client_order_id(symbol: str, side: str, bar_timestamp: str) -> str:
    """Build a stable id so retrying the same bar cannot duplicate an order."""
    suffix = sha256(f"{symbol}:{side}:{bar_timestamp}".encode("utf-8")).hexdigest()[:24]
    return f"nova-{suffix}"


def user_file_paths(user_id: str) -> tuple[Path, Path, Path]:
    """Return private config, status, and log paths without storing the cookie ID."""
    user_hash = sha256(user_id.encode("ascii")).hexdigest()[:24]
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return (
        APP_DATA_DIR / f"paper-trader-{user_hash}.json",
        APP_DATA_DIR / f"paper-trader-{user_hash}.status.json",
        APP_DATA_DIR / f"paper-trader-{user_hash}.log",
    )


def user_history_path(user_id: str) -> Path:
    """Return the private JSONL audit path for a browser's paper monitor."""
    user_hash = sha256(user_id.encode("ascii")).hexdigest()[:24]
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return APP_DATA_DIR / f"paper-trader-{user_hash}.history.jsonl"


def append_worker_history(
    path: Path,
    kind: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Append one observable worker event without allowing audit I/O to stop trading."""
    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "message": message,
    }
    if details:
        event["details"] = details
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


def start_worker(
    user_id: str,
    symbols: list[str],
    max_order_notional: float,
    max_daily_loss: float,
    consent_confirmed: bool,
) -> int:
    """Persist validated paper limits and start an independent worker process."""
    config_path, status_path, log_path = user_file_paths(user_id)
    history_path = user_history_path(user_id)
    if not consent_confirmed:
        raise ValueError("Explicit user consent is required before starting paper orders.")
    symbols = parse_symbols(",".join(symbols))
    if not 1 <= max_order_notional <= 1000:
        raise ValueError("Maximum paper order value must be between $1 and $1,000.")
    if not 1 <= max_daily_loss <= 5000:
        raise ValueError("Daily paper loss limit must be between $1 and $5,000.")

    previous_status = read_json(status_path)
    previous_config = read_json(config_path)
    if previous_status.get("state") == "stopping":
        try:
            heartbeat = datetime.fromisoformat(previous_status["heartbeat"])
            is_recent = (datetime.now(timezone.utc) - heartbeat).total_seconds() < POLL_SECONDS * 3
        except (KeyError, TypeError, ValueError):
            is_recent = False
        if is_recent:
            raise RuntimeError("The previous paper monitor is still stopping; try again shortly.")
    if previous_config.get("active") and previous_status.get("state") in {
        "starting",
        "watching",
        "risk_halt",
        "error",
    }:
        try:
            heartbeat = datetime.fromisoformat(previous_status["heartbeat"])
            is_recent = (datetime.now(timezone.utc) - heartbeat).total_seconds() < POLL_SECONDS * 3
        except (KeyError, TypeError, ValueError):
            is_recent = False
        if is_recent:
            raise RuntimeError("A paper monitor is already running for this browser.")

    config = {
        "active": True,
        "mode": "paper",
        "consent_confirmed": True,
        "consent_at": datetime.now(timezone.utc).isoformat(),
        "symbols": symbols,
        "max_order_notional": float(max_order_notional),
        "max_daily_loss": float(max_daily_loss),
        "interval_seconds": POLL_SECONDS,
        "strategy": "1-minute 12/26 EMA + 50 EMA regime + RSI/volume confirmation + 3% stop",
    }
    write_json(config_path, config)
    starting_status = _status_payload(
        state="starting",
        message="Starting paper-only monitor; orders require the configured risk limits.",
        heartbeat=datetime.now(timezone.utc),
    )
    today = datetime.now(MARKET_TIMEZONE).date().isoformat()
    if previous_status.get("market_date") == today:
        starting_status["market_date"] = today
        starting_status["starting_equity"] = previous_status.get("starting_equity")
    write_json(status_path, starting_status)
    append_worker_history(
        history_path,
        "started",
        "Paper monitor process started.",
        {"symbols": symbols, "pid_pending": True, "timeframe": BAR_TIMEFRAME},
    )

    env_names = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "CREDENTIAL_STORE_KEY",
    )
    worker_env = {name: os.environ[name] for name in env_names if name in os.environ}
    scripts_dir = sysconfig.get_path("scripts")
    worker_env["PATH"] = os.pathsep.join(
        path for path in (scripts_dir, worker_env.get("PATH", "")) if path
    )
    worker_env.update(
        {
            "PYTHONPATH": str(PROJECT_ROOT),
            "NOVA_BROWSER_ID": user_id,
            "NOVA_TRADER_CONFIG": str(config_path),
            "NOVA_TRADER_STATUS": str(status_path),
            "NOVA_TRADER_HISTORY": str(history_path),
        }
    )

    creation_flags = 0
    popen_options: dict[str, Any] = {}
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        popen_options["start_new_session"] = True

    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [sys.executable, "-m", "agent.paper_trader"],
                cwd=PROJECT_ROOT,
                env=worker_env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
                **popen_options,
            )
    except OSError as exc:
        config["active"] = False
        write_json(config_path, config)
        write_json(
            status_path,
            _status_payload(
                state="error",
                message=f"Could not start the paper worker: {type(exc).__name__}: {exc}",
                heartbeat=datetime.now(timezone.utc),
            ),
        )
        raise
    return process.pid


def request_worker_stop(user_id: str) -> None:
    """Ask the monitor to stop safely before its next polling cycle."""
    config_path, status_path, _ = user_file_paths(user_id)
    config = read_json(config_path)
    if not config:
        return
    status = read_json(status_path)
    config["active"] = False
    write_json(config_path, config)
    stopping_status = _status_payload(
        state="stopping",
        message="Stop requested; the worker will stop before its next cycle.",
        heartbeat=datetime.now(timezone.utc),
    )
    if status.get("pid"):
        stopping_status["pid"] = status["pid"]
    write_json(status_path, stopping_status)


def read_json(path: Path) -> dict[str, Any]:
    """Read a worker state file; missing files have an empty initial state."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except PermissionError:
        time.sleep(0.05)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError):
            return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid worker state file: {path.name}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a worker state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary_path.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02)


class AlpacaPaperClient:
    """Small REST client pinned to Alpaca's paper-trading and IEX endpoints."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": secret_key,
        }
        self.trading = httpx.Client(
            base_url=TRADING_API_URL,
            headers=headers,
            timeout=15,
            transport=transport,
        )
        self.market_data = httpx.Client(
            base_url=MARKET_DATA_URL,
            headers=headers,
            timeout=15,
            transport=transport,
        )

    def close(self) -> None:
        self.trading.close()
        self.market_data.close()

    def clock(self) -> dict[str, Any]:
        response = self.trading.get("/v2/clock")
        response.raise_for_status()
        return response.json()

    def account(self) -> dict[str, Any]:
        response = self.trading.get("/v2/account")
        response.raise_for_status()
        return response.json()

    def bars(self, symbol: str) -> list[dict[str, Any]]:
        response = self.market_data.get(
            f"/v2/stocks/{symbol}/bars",
            params={"timeframe": BAR_TIMEFRAME, "limit": 80, "feed": "iex", "sort": "asc"},
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("bars", [])

    def position(self, symbol: str) -> dict[str, Any] | None:
        response = self.trading.get(f"/v2/positions/{symbol}")
        if response.status_code == httpx.codes.NOT_FOUND:
            return None
        response.raise_for_status()
        return response.json()

    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.trading.post("/v2/orders", json=payload)
        response.raise_for_status()
        return response.json()


def _is_fresh_bar(timestamp: str, now: datetime) -> bool:
    bar_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return -120 <= (now - bar_time).total_seconds() <= BAR_SECONDS + 120


def _order_payload(
    symbol: str,
    side: str,
    bar_timestamp: str,
    notional: float,
    position: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "symbol": symbol,
        "side": side,
        "type": "market",
        "time_in_force": "day",
        "client_order_id": make_client_order_id(symbol, side, bar_timestamp),
    }
    if side == "buy":
        payload["notional"] = round(notional, 2)
    elif position is not None:
        payload["qty"] = position["qty"]
    else:
        raise ValueError("A sell order requires an existing long position.")
    return payload


def _status_payload(
    *,
    state: str,
    message: str,
    heartbeat: datetime,
    **details: Any,
) -> dict[str, Any]:
    return {
        "state": state,
        "message": message,
        "heartbeat": heartbeat.isoformat(),
        "pid": os.getpid(),
        **details,
    }


def run_worker(
    user_id: str,
    config_path: Path,
    status_path: Path,
    client: AlpacaPaperClient | None = None,
) -> None:
    """Monitor configured symbols and submit guarded paper orders until stopped."""
    history_path = Path(
        os.getenv("NOVA_TRADER_HISTORY", str(config_path.with_suffix(".history.jsonl")))
    )
    append_worker_history(history_path, "worker_started", "Worker process entered its run loop.")
    config = read_json(config_path)
    if not config.get("active"):
        append_worker_history(history_path, "stopped", "Worker found an inactive configuration and stopped.")
        write_json(
            status_path,
            _status_payload(
                state="stopped",
                message="Paper trading is not enabled.",
                heartbeat=datetime.now(timezone.utc),
            ),
        )
        return
    if config.get("mode") != "paper" or config.get("consent_confirmed") is not True:
        append_worker_history(history_path, "error", "Worker rejected configuration that was not explicitly paper mode.")
        config["active"] = False
        write_json(config_path, config)
        write_json(
            status_path,
            _status_payload(
                state="error",
                message="The worker requires explicit paper-trading consent and paper mode.",
                heartbeat=datetime.now(timezone.utc),
            ),
        )
        return

    store = CredentialStore(
        APP_DATA_DIR / "credentials.sqlite3",
        encryption_key=os.getenv("CREDENTIAL_STORE_KEY"),
    )
    api_key = store.load(user_id, "alpaca_api_key") or os.getenv("ALPACA_API_KEY", "")
    secret_key = store.load(user_id, "alpaca_secret_key") or os.getenv("ALPACA_SECRET_KEY", "")
    if not api_key or not secret_key:
        append_worker_history(history_path, "error", "Worker stopped because Alpaca paper credentials are missing.")
        config["active"] = False
        write_json(config_path, config)
        write_json(
            status_path,
            _status_payload(
                state="error",
                message="Alpaca paper credentials are missing.",
                heartbeat=datetime.now(timezone.utc),
            ),
        )
        return

    active_client = client or AlpacaPaperClient(api_key, secret_key)
    owns_client = client is None
    previous_status = read_json(status_path)
    market_date = ""
    starting_equity: float | None = None
    last_processed_bars: dict[str, str] = {}
    last_logged_state: str | None = None

    def log_state(kind: str, message: str, details: dict[str, Any] | None = None) -> None:
        nonlocal last_logged_state
        state_key = f"{kind}:{message}"
        if state_key != last_logged_state:
            append_worker_history(history_path, kind, message, details)
            last_logged_state = state_key

    if previous_status.get("market_date") == datetime.now(ZoneInfo("America/New_York")).date().isoformat():
        market_date = previous_status["market_date"]
        starting_equity = previous_status.get("starting_equity")

    try:
        while True:
            config = read_json(config_path)
            if not config.get("active"):
                append_worker_history(history_path, "stopped", "Worker stopped after a user stop request.")
                write_json(
                    status_path,
                    _status_payload(
                        state="stopped",
                        message="Paper trading stopped by the user.",
                        heartbeat=datetime.now(timezone.utc),
                    ),
                )
                return

            now = datetime.now(timezone.utc)
            try:
                if not is_regular_market_session(now):
                    log_state(
                        "waiting",
                        "Waiting for regular U.S. stock-market hours.",
                        {"session": "09:30-16:00 America/New_York weekdays"},
                    )
                    write_json(
                        status_path,
                        _status_payload(
                            state="watching",
                            message="Waiting for regular U.S. stock-market hours (9:30 AM–4:00 PM Eastern).",
                            heartbeat=now,
                        ),
                    )
                    time.sleep(POLL_SECONDS)
                    continue
                symbols = parse_symbols(",".join(config.get("symbols", [])))
                max_order_notional = float(config["max_order_notional"])
                max_daily_loss = float(config["max_daily_loss"])
                if not 1 <= max_order_notional <= 1000:
                    raise ValueError("Configured maximum order value exceeds the paper limit.")
                if not 1 <= max_daily_loss <= 5000:
                    raise ValueError("Configured daily loss limit exceeds the paper limit.")
                account = active_client.account()
                equity = float(account["equity"])
                today = datetime.now(MARKET_TIMEZONE).date().isoformat()
                if market_date != today or starting_equity is None:
                    market_date = today
                    starting_equity = equity
                daily_loss = max(0.0, starting_equity - equity)
                if daily_loss >= max_daily_loss:
                    log_state(
                        "risk_halt",
                        "Daily paper loss limit reached; no more orders today.",
                        {"daily_loss": round(daily_loss, 2), "limit": max_daily_loss},
                    )
                    write_json(
                        status_path,
                        _status_payload(
                            state="risk_halt",
                            message="Daily paper loss limit reached; no more orders today.",
                            heartbeat=now,
                            market_date=market_date,
                            starting_equity=starting_equity,
                            equity=equity,
                            daily_loss=round(daily_loss, 2),
                        ),
                    )
                    time.sleep(POLL_SECONDS)
                    continue

                if account.get("trading_blocked"):
                    raise ValueError("Alpaca reports that paper trading is blocked for this account.")

                clock = active_client.clock()
                if not clock.get("is_open", False):
                    log_state("market_closed", "Alpaca reported that the market is closed.")
                    write_json(
                        status_path,
                        _status_payload(
                            state="watching",
                            message="Monitoring is active; the US equity market is closed.",
                            heartbeat=now,
                            market_date=market_date,
                            starting_equity=starting_equity,
                            equity=equity,
                            daily_loss=round(daily_loss, 2),
                        ),
                    )
                else:
                    actions: list[str] = []
                    for symbol in symbols:
                        bars = active_client.bars(symbol)
                        if len(bars) < 50:
                            continue
                        bar_timestamp = str(bars[-1]["t"])
                        if not _is_fresh_bar(bar_timestamp, now):
                            continue
                        position = active_client.position(symbol)
                        if last_processed_bars.get(symbol) == bar_timestamp:
                            continue
                        last_processed_bars[symbol] = bar_timestamp
                        signal = trend_momentum_signal(bars, position)
                        if signal is None:
                            continue
                        if signal == "buy" and position is None:
                            order = active_client.submit_order(
                                _order_payload(
                                    symbol,
                                    "buy",
                                    bar_timestamp,
                                    max_order_notional,
                                    None,
                                )
                            )
                            actions.append(f"Submitted paper buy for {symbol} ({order.get('id', 'accepted')}).")
                            append_worker_history(
                                history_path,
                                "order_submitted",
                                f"Submitted paper buy for {symbol}.",
                                {"symbol": symbol, "side": "buy", "order_id": order.get("id", "accepted"), "bar": bar_timestamp},
                            )
                        elif signal == "sell" and position is not None and float(position["qty"]) > 0:
                            order = active_client.submit_order(
                                _order_payload(
                                    symbol,
                                    "sell",
                                    bar_timestamp,
                                    max_order_notional,
                                    position,
                                )
                            )
                            actions.append(f"Submitted paper sell for {symbol} ({order.get('id', 'accepted')}).")
                            append_worker_history(
                                history_path,
                                "order_submitted",
                                f"Submitted paper sell for {symbol}.",
                                {"symbol": symbol, "side": "sell", "order_id": order.get("id", "accepted"), "bar": bar_timestamp},
                            )

                    write_json(
                        status_path,
                        _status_payload(
                            state="watching",
                            message="; ".join(actions) if actions else "Monitoring Alpaca paper-market data.",
                            heartbeat=now,
                            market_date=market_date,
                            starting_equity=starting_equity,
                            equity=equity,
                            daily_loss=round(daily_loss, 2),
                            symbols=symbols,
                        ),
                    )
                    if actions:
                        append_worker_history(
                            history_path,
                            "cycle_complete",
                            "Monitor cycle completed with paper actions.",
                            {"actions": actions, "symbols_checked": symbols},
                        )
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                message = (
                    "Alpaca rejected the paper credentials (401/403). Check the paper keys."
                    if status_code in (401, 403)
                    else f"Alpaca API request failed with HTTP {status_code}."
                )
                append_worker_history(history_path, "error", message, {"status_code": status_code})
                write_json(
                    status_path,
                    _status_payload(state="error", message=message, heartbeat=now),
                )
                if status_code in (401, 403):
                    config = read_json(config_path)
                    config["active"] = False
                    write_json(config_path, config)
                    return
            except (httpx.RequestError, KeyError, TypeError, ValueError) as exc:
                append_worker_history(
                    history_path,
                    "error",
                    f"Paper monitor error: {type(exc).__name__}: {exc}",
                )
                write_json(
                    status_path,
                    _status_payload(
                        state="error",
                        message=f"Paper monitor error: {type(exc).__name__}: {exc}",
                        heartbeat=now,
                    ),
                )

            time.sleep(POLL_SECONDS)
        write_json(
            status_path,
            _status_payload(
                state="stopped",
                message="Paper trading stopped by the user.",
                heartbeat=datetime.now(timezone.utc),
            ),
        )
    finally:
        if owns_client:
            active_client.close()


def main() -> None:
    """Worker process entry point."""
    user_id = os.getenv("NOVA_BROWSER_ID", "")
    config_path = Path(os.getenv("NOVA_TRADER_CONFIG", ""))
    status_path = Path(os.getenv("NOVA_TRADER_STATUS", ""))
    if not user_id or not config_path.is_file() or not status_path.parent.exists():
        raise RuntimeError("The paper trader worker requires valid app-generated configuration.")
    run_worker(user_id, config_path, status_path)


if __name__ == "__main__":
    main()

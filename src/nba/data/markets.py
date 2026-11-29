"""Prediction-market odds for one game: Kalshi and Polymarket, both public and keyless.

Kalshi lists each game as an event ``KXNBAGAME-26NOV28INDCHI`` (date, away, home) with a
market per team; Polymarket as ``nba-ind-chi-2026-11-28``, whose moneyline market has an
outcome per team nickname. Both give the current price and a minute-by-minute history,
which is what the game page draws next to the model.

Prices are the market's chance that the home team wins, 0-1. Failures (a game not
listed yet, a timeout) give None: odds are a garnish, never a reason for a page to fail.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
POLY_GAMMA = "https://gamma-api.polymarket.com"
POLY_CLOB = "https://clob.polymarket.com"
HEADERS = {"User-Agent": "nba-ratings/1.0", "Accept": "application/json"}
TIMEOUT = 8


def _get(url: str):
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.load(resp)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        log.info("market request failed: %s: %s", url, exc)
        return None


def _f(v) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------- Kalshi


def kalshi_event(away: str, home: str, date: str) -> str:
    d = dt.date.fromisoformat(date)
    return f"KXNBAGAME-{d:%y}{d:%b}{d:%d}".upper() + f"{away}{home}"


def kalshi_prices() -> dict[str, float]:
    """{event ticker: home price} for every open NBA game market, in one request."""
    data = _get(f"{KALSHI}/markets?series_ticker=KXNBAGAME&status=open&limit=1000")
    out: dict[str, float] = {}
    for m in (data or {}).get("markets", []):
        event, _, team = m["ticker"].rpartition("-")
        if event.endswith(team):  # the home team's market: tickers end AWAYHOME-HOME
            price = _kalshi_price(m)
            if price is not None:
                out[event] = price
    return out


def _kalshi_price(m: dict) -> float | None:
    bid, ask = _f(m.get("yes_bid_dollars")), _f(m.get("yes_ask_dollars"))
    if bid and ask and ask - bid <= 0.1:
        return (bid + ask) / 2
    return _f(m.get("last_price_dollars"))


def kalshi(away: str, home: str, date: str, start: int, end: int) -> dict | None:
    """The home team's market: price now and the minute-by-minute history between the
    epoch seconds ``start`` and ``end``."""
    event = kalshi_event(away, home, date)
    data = _get(f"{KALSHI}/markets?event_ticker={event}")
    markets = (data or {}).get("markets") or []
    m = next((x for x in markets if x["ticker"].endswith(f"-{home}")), None)
    if m is None:
        return None
    candles = end > start and _get(
        f"{KALSHI}/series/KXNBAGAME/markets/{m['ticker']}/candlesticks"
        f"?start_ts={start}&end_ts={end}&period_interval=1"
    )
    history = []
    for c in (candles or {}).get("candlesticks", []):
        p = _f(c.get("price", {}).get("close_dollars"))
        if p is None:  # no trade that minute: the quote's midpoint
            bid = _f(c.get("yes_bid", {}).get("close_dollars"))
            ask = _f(c.get("yes_ask", {}).get("close_dollars"))
            p = (bid + ask) / 2 if bid is not None and ask is not None else None
        if p is not None:
            history.append([int(c["end_period_ts"]), round(p, 4)])
    price = _kalshi_price(m)
    if m.get("result") in ("yes", "no"):
        price = 1.0 if m["result"] == "yes" else 0.0
    return {
        "price": price,
        "volume": _f(m.get("volume_fp")),
        "url": f"https://kalshi.com/markets/kxnbagame/{event.lower()}",
        "history": history,
    }


# --------------------------------------------------------------------- Polymarket


def polymarket_slug(away: str, home: str, date: str) -> str:
    return f"nba-{away.lower()}-{home.lower()}-{date}"


_listed: dict[tuple, tuple[float, tuple]] = {}  # Polymarket listings found, for LISTING_TTL
LISTING_TTL = 30 * 60


def _poly_market(away: str, home: str, date: str, home_name: str) -> tuple | None:
    """(moneyline market, index of the home outcome, slug). A listing found is reused for
    half an hour (its token ids never change; prices come from the order book)."""
    key = (away, home, date, home_name)
    hit = _listed.get(key)
    if hit and hit[0] > time.time():
        return hit[1]
    found = _find_poly_market(away, home, date, home_name)
    if found:
        _listed[key] = (time.time() + LISTING_TTL, found)
    return found


def _find_poly_market(away: str, home: str, date: str, home_name: str) -> tuple | None:
    slug = polymarket_slug(away, home, date)
    events = _get(f"{POLY_GAMMA}/events?slug={urllib.parse.quote(slug)}")
    if not events:
        return None
    markets = events[0].get("markets", [])
    m = next((x for x in markets if x.get("slug") == slug), None) or next(
        (x for x in markets if x.get("sportsMarketType") == "moneyline"), None
    )
    if m is None:
        return None
    outcomes = json.loads(m.get("outcomes") or "[]")
    # Outcomes are team nicknames ("Pacers", "Bulls"), away team first.
    i = outcomes.index(home_name) if home_name in outcomes else 1
    return m, i, slug


def _poly_price(m: dict, i: int) -> float | None:
    """The order book's midpoint for outcome ``i``; the listing's own price lags by
    minutes during a game, so it is only the fallback (and the answer once settled)."""
    tokens = json.loads(m.get("clobTokenIds") or "[]")
    if i < len(tokens) and not m.get("closed"):
        mid = _f((_get(f"{POLY_CLOB}/midpoint?token_id={tokens[i]}") or {}).get("mid"))
        if mid is not None:
            return mid
    prices = json.loads(m.get("outcomePrices") or "[]")
    return _f(prices[i]) if i < len(prices) else None


def polymarket_price(away: str, home: str, date: str, home_name: str) -> float | None:
    found = _poly_market(away, home, date, home_name)
    return _poly_price(*found[:2]) if found else None


def polymarket(
    away: str, home: str, date: str, home_name: str, start: int, end: int
) -> dict | None:
    found = _poly_market(away, home, date, home_name)
    if not found:
        return None
    m, i, slug = found
    tokens = json.loads(m.get("clobTokenIds") or "[]")
    history = []
    if i < len(tokens) and end > start:
        data = _get(
            f"{POLY_CLOB}/prices-history?market={tokens[i]}&startTs={start}&endTs={end}&fidelity=1"
        )
        history = [[int(x["t"]), round(float(x["p"]), 4)] for x in (data or {}).get("history", [])]
    return {
        "price": _poly_price(m, i),
        "volume": _f(m.get("volumeNum") or m.get("volume")),
        "url": f"https://polymarket.com/event/{slug}",
        "history": history,
    }

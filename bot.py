# -*- coding: utf-8 -*-
import asyncio
import base64
import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import numpy as np
import pandas as pd
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler, MessageHandler,
    ContextTypes, filters
)

# ============================== CONFIG ==============================
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]
API_URL = "https://api.twelvedata.com"
PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD"]
TIMEFRAMES = {
    "M1": {"api": "1min", "minutes": 1},
    "M5": {"api": "5min", "minutes": 5},
    "M15": {"api": "15min", "minutes": 15},  # contexto interno
}
MIN_CANDLES = 100
MAX_CANDLES = 500
REQUEST_TIMEOUT = 25
MAX_QUOTEX_DIFF_PIPS = float(os.getenv("QUOTEX_MAX_PRICE_DIFF_PIPS", "2.0"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
PAIR_CACHE, PAIR_CACHE_TIME = [], 0
USER_STATE, USER_LOCKS = {}, {}
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("forex_bot")


# ============================== HELPERS / API ==============================
def utc_now():
    return datetime.now(timezone.utc)

def safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default

def get_user_lock(uid):
    if uid not in USER_LOCKS:
        USER_LOCKS[uid] = asyncio.Lock()
    return USER_LOCKS[uid]

def pip_size(symbol):
    return 0.01 if symbol.endswith("/JPY") else 0.0001

def next_candle_time(tf):
    minutes = TIMEFRAMES[tf]["minutes"]
    now = utc_now()
    total = now.hour * 60 + now.minute
    nxt = ((total // minutes) + 1) * minutes
    days, nxt = divmod(nxt, 1440)
    result = now.replace(hour=nxt // 60, minute=nxt % 60, second=0, microsecond=0)
    return result + timedelta(days=days)

def api_price_format(symbol, price):
    digits = 3 if symbol.endswith("/JPY") else 5
    return f"{price:.{digits}f}"

async def api_get(endpoint, params=None):
    query = dict(params or {})
    query["apikey"] = TWELVE_DATA_API_KEY
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(f"{API_URL}/{endpoint}", params=query) as response:
            data = await response.json(content_type=None)
            if response.status != 200:
                raise RuntimeError(f"Error HTTP Twelve Data: {response.status}")
            if isinstance(data, dict) and (data.get("status") == "error" or data.get("code")):
                raise RuntimeError(data.get("message", "Error de Twelve Data"))
            return data

async def get_forex_pairs(force=False):
    global PAIR_CACHE, PAIR_CACHE_TIME
    now = time.time()
    if PAIR_CACHE and not force and now - PAIR_CACHE_TIME < 1800:
        return PAIR_CACHE.copy()
    data = await api_get("forex_pairs")
    available = {
        str(item.get("symbol", "")).strip().upper().replace(" ", "")
        for item in data.get("data", []) if item.get("symbol")
    }
    pairs = [pair for pair in PAIRS if pair.upper().replace(" ", "") in available]
    if not pairs:
        raise RuntimeError("Twelve Data no confirmÃ³ ninguno de los pares configurados.")
    PAIR_CACHE, PAIR_CACHE_TIME = pairs, now
    return pairs.copy()

async def get_candles(symbol, interval, outputsize=MAX_CANDLES):
    data = await api_get("time_series", {
        "symbol": symbol, "interval": interval, "outputsize": outputsize,
        "timezone": "UTC", "format": "JSON"
    })
    values = data.get("values")
    if not values:
        raise RuntimeError(f"No llegaron velas para {symbol} ({interval}).")
    df = pd.DataFrame(values)
    required = ["datetime", "open", "high", "low", "close"]
    if any(col not in df.columns for col in required):
        raise RuntimeError("La respuesta de velas estÃ¡ incompleta.")
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = (df.dropna(subset=required).sort_values("datetime")
            .drop_duplicates("datetime").set_index("datetime"))
    mins = {"1min": 1, "5min": 5, "15min": 15}[interval]
    df = df[df.index + pd.Timedelta(minutes=mins) <= pd.Timestamp(utc_now())]
    if len(df) < MIN_CANDLES:
        raise RuntimeError(f"Datos insuficientes: {len(df)} velas; se necesitan {MIN_CANDLES}.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise RuntimeError("Se recibieron precios no vÃ¡lidos.")
    if (df.high < df[["open", "close", "low"]].max(axis=1)).any():
        raise RuntimeError("Hay velas OHLC inconsistentes (mÃ¡ximo).")
    if (df.low > df[["open", "close", "high"]].min(axis=1)).any():
        raise RuntimeError("Hay velas OHLC inconsistentes (mÃ­nimo).")
    return df.tail(outputsize).copy()

async def get_analysis_frames(symbol):
    labels = {"M1": "1min", "M5": "5min", "M15": "15min"}
    tasks = {tf: get_candles(symbol, interval) for tf, interval in labels.items()}
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    frames = {}
    for tf, result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.warning("No se obtuvo %s: %s", tf, result)
        else:
            frames[tf] = result
    if not frames:
        raise RuntimeError("No se pudieron descargar velas.")
    return frames

async def get_live_twelve_price(symbol):
    data = await api_get("price", {"symbol": symbol})
    price = safe_float(data.get("price")) if isinstance(data, dict) else 0
    if price <= 0:
        raise RuntimeError("Twelve Data no devolviÃ³ un precio vÃ¡lido.")
    return price


# ============================== INDICATORS ==============================
def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)

def atr(df, period=14):
    prev = df.close.shift(1)
    tr = pd.concat([df.high-df.low, (df.high-prev).abs(), (df.low-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

def adx_calc(df, period=14):
    up, down = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > down) & (up > 0), up, 0), index=df.index)
    minus = pd.Series(np.where((down > up) & (down > 0), down, 0), index=df.index)
    av = atr(df, period).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1/period, adjust=False).mean()/av
    mdi = 100 * minus.ewm(alpha=1/period, adjust=False).mean()/av
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    return pdi.fillna(0), mdi.fillna(0), dx.ewm(alpha=1/period, adjust=False, min_periods=period).mean().fillna(0)

def indicators(df):
    d = df.copy()
    c, h, l = d.close, d.high, d.low
    for n in [5, 9, 12, 20, 21, 26, 50, 100, 200]:
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    for n in [20, 50, 100, 200]:
        d[f"sma{n}"] = c.rolling(n).mean()
    for n in [7, 9, 14, 21]:
        d[f"rsi{n}"] = rsi(c, n)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["macd"] = e12-e26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d.macd-d.macd_signal
    d["atr"] = atr(d)
    d["pdi"], d["mdi"], d["adx"] = adx_calc(d)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d["bbmid"], d["bbup"], d["bblo"] = mid, mid+2*sd, mid-2*sd
    d["bbwidth"] = (d.bbup-d.bblo)/mid.replace(0, np.nan)
    lo, hi = l.rolling(14).min(), h.rolling(14).max()
    d["stochk"] = 100*(c-lo)/(hi-lo).replace(0, np.nan)
    d["stochd"] = d.stochk.rolling(3).mean()
    tp = (h+l+c)/3
    mean = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x-np.mean(x))), raw=True)
    d["cci"] = (tp-mean)/(0.015*mad.replace(0, np.nan))
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    d["wr"] = -100*(hh-c)/(hh-ll).replace(0, np.nan)
    d["roc5"], d["roc10"], d["mom10"] = c.pct_change(5)*100, c.pct_change(10)*100, c-c.shift(10)
    d["donhi"], d["donlo"] = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    d["keltmid"] = c.ewm(span=20, adjust=False).mean()
    d["keltup"], d["keltlo"] = d.keltmid+2*d.atr, d.keltmid-2*d.atr
    d["zscore"] = (c-c.rolling(30).mean())/c.rolling(30).std(ddof=0).replace(0, np.nan)
    d["eff"] = (c-c.shift(10)).abs()/c.diff().abs().rolling(10).sum().replace(0, np.nan)
    d["slope"] = c.rolling(20).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=True)
    d["ha_close"] = (d.open+h+l+c)/4
    d["ha_open"] = ((d.open.shift(1)+c.shift(1))/2).fillna((d.open+c)/2)
    d["tenkan"] = (h.rolling(9).max()+l.rolling(9).min())/2
    d["kijun"] = (h.rolling(26).max()+l.rolling(26).min())/2
    d["span_a"] = (d.tenkan+d.kijun)/2
    d["span_b"] = (h.rolling(52).max()+l.rolling(52).min())/2
    d["obv"] = (np.sign(c.diff()).fillna(0)*d.volume.fillna(0)).cumsum() if "volume" in d else np.nan
    d["vwap_proxy"] = ((tp*d.volume).rolling(20).sum()/d.volume.rolling(20).sum().replace(0, np.nan)
                       if "volume" in d else np.nan)
    return d.replace([np.inf, -np.inf], np.nan)


# ============================== CANDLE / STRUCTURE ==============================
def candle_data(df):
    a, b = df.iloc[-1], df.iloc[-2]
    body = abs(a.close-a.open)
    rng = max(a.high-a.low, 1e-12)
    upper, lower = a.high-max(a.open,a.close), min(a.open,a.close)-a.low
    return {
        "bull_engulf": b.close < b.open and a.close > a.open and a.open <= b.close and a.close >= b.open,
        "bear_engulf": b.close > b.open and a.close < a.open and a.open >= b.close and a.close <= b.open,
        "bull_pin": lower > max(body,1e-12)*2 and lower > upper*1.5 and a.close > a.open,
        "bear_pin": upper > max(body,1e-12)*2 and upper > lower*1.5 and a.close < a.open,
        "doji": body/rng < .10,
        "inside": a.high < b.high and a.low > b.low,
        "outside": a.high > b.high and a.low < b.low,
        "bull_marubozu": a.close>a.open and upper/rng<.08 and lower/rng<.08,
        "bear_marubozu": a.close<a.open and upper/rng<.08 and lower/rng<.08,
        "three_up": len(df)>=3 and all(df.close.iloc[-i] > df.open.iloc[-i] for i in [1,2,3]),
        "three_down": len(df)>=3 and all(df.close.iloc[-i] < df.open.iloc[-i] for i in [1,2,3]),
    }

def structure_data(df):
    r = df.iloc[-1]
    prior_high = float(df.high.iloc[-21:-1].max())
    prior_low = float(df.low.iloc[-21:-1].min())
    atrv = max(safe_float(r.atr), 1e-12)
    ph = df.high.iloc[-80:-1]
    pl = df.low.iloc[-80:-1]
    eqh = any(abs(float(x)-float(y)) <= atrv*.12 for i,x in enumerate(ph) for y in ph.iloc[i+1:])
    eql = any(abs(float(x)-float(y)) <= atrv*.12 for i,x in enumerate(pl) for y in pl.iloc[i+1:])
    bull_fvg = r.low > df.high.iloc[-3]
    bear_fvg = r.high < df.low.iloc[-3]
    return {
        "bos_up": r.close > prior_high and r.close > r.open,
        "bos_dn": r.close < prior_low and r.close < r.open,
        "sweep_hi": r.high > prior_high and r.close < prior_high,
        "sweep_lo": r.low < prior_low and r.close > prior_low,
        "eqh": eqh, "eql": eql,
        "bull_fvg": bull_fvg, "bear_fvg": bear_fvg,
        "demand": abs(r.close-float(pl.min())) <= atrv*.35,
        "supply": abs(r.close-float(ph.max())) <= atrv*.35,
        "premium": r.close > (float(ph.max())+float(pl.min()))/2,
        "discount": r.close < (float(ph.max())+float(pl.min()))/2,
        "support": float(pl.min()), "resistance": float(ph.max()),
    }


# ============================== ADVANCED CONTEXT BLOCKS ==============================
def advanced_market_context(df):
    """Features derived only from OHLC/provider fields; proxies are labelled honestly."""
    d = df.tail(120).copy()
    r = d.iloc[-1]
    atrv = max(safe_float(r.atr), 1e-12)
    typical = (d.high + d.low + d.close) / 3.0
    lo, hi = float(d.low.min()), float(d.high.max())
    if hi <= lo:
        poc = float(r.close)
        value_low = value_high = poc
        profile_label = "distribuciÃ³n de velas (TPO/proxy; no volumen real)"
    else:
        weights = None
        profile_label = "distribuciÃ³n de velas (TPO/proxy; no volumen real)"
        if "volume" in d.columns and d.volume.notna().sum() > 20 and (d.volume.fillna(0) > 0).sum() > 20:
            weights = d.volume.fillna(0).to_numpy(dtype=float)
            profile_label = "perfil ponderado por volumen informado por el proveedor"
        hist, edges = np.histogram(typical.to_numpy(dtype=float), bins=24, range=(lo, hi), weights=weights)
        centers = (edges[:-1] + edges[1:]) / 2
        poc = float(centers[int(np.argmax(hist))]) if len(hist) and np.max(hist) > 0 else float(r.close)
        order = np.argsort(hist)[::-1]
        total = float(hist.sum())
        chosen = []
        acc = 0.0
        for idx in order:
            chosen.append(int(idx)); acc += float(hist[idx])
            if total <= 0 or acc >= total * .70:
                break
        value_low = float(edges[min(chosen)]) if chosen else poc
        value_high = float(edges[max(chosen)+1]) if chosen else poc
    # Candle-pressure proxy is not exchange order flow or bid/ask delta.
    ranges = (d.high - d.low).replace(0, np.nan)
    pressure = (((d.close - d.open) / ranges).replace([np.inf, -np.inf], np.nan).fillna(0).tail(8)).mean()
    # Swing sequence: compare two recent 5-bar pivot windows.
    recent = d.tail(50)
    highs = recent.high.to_numpy(dtype=float)
    lows = recent.low.to_numpy(dtype=float)
    piv_hi = [i for i in range(2, len(highs)-2) if highs[i] >= max(highs[i-2:i+3])]
    piv_lo = [i for i in range(2, len(lows)-2) if lows[i] <= min(lows[i-2:i+3])]
    swing_score = 0.0
    if len(piv_hi) >= 2 and len(piv_lo) >= 2:
        hh = highs[piv_hi[-1]] > highs[piv_hi[-2]]
        hl = lows[piv_lo[-1]] > lows[piv_lo[-2]]
        lh = highs[piv_hi[-1]] < highs[piv_hi[-2]]
        ll = lows[piv_lo[-1]] < lows[piv_lo[-2]]
        swing_score = 1.0 if hh and hl else -1.0 if lh and ll else .35 if hh or hl else -.35 if lh or ll else 0.0
    # Fib position in recent range is contextual, not a standalone reversal signal.
    swing_high, swing_low = float(recent.high.max()), float(recent.low.min())
    mid = (swing_high + swing_low) / 2.0
    fib618 = swing_high - (swing_high - swing_low) * .618
    fib_score = 1.0 if r.close > mid and r.close > fib618 else -1.0 if r.close < mid and r.close < fib618 else 0.0
    atr_series = d.atr.dropna()
    atr_median = float(atr_series.tail(50).median()) if len(atr_series) else atrv
    atr_ratio = atrv / max(atr_median, 1e-12)
    volatility_score = float(np.sign(r.close-r.open)) if atr_ratio >= 1.15 else 0.0
    # Session labels are approximate UTC windows; daylight-saving shifts can move them.
    hour = int(d.index[-1].hour) if hasattr(d.index[-1], "hour") else utc_now().hour
    sessions = []
    if 0 <= hour < 8: sessions.append("Asia")
    if 7 <= hour < 16: sessions.append("Londres")
    if 12 <= hour < 21: sessions.append("Nueva York")
    session_name = " + ".join(sessions) if sessions else "TransiciÃ³n / baja actividad"
    session_score = float(np.sign((d.close.tail(8)-d.open.tail(8)).mean()))
    # Breakout retest proxy: recent close has crossed a prior range and retested its edge.
    prior_hi = float(d.high.iloc[-21:-2].max())
    prior_lo = float(d.low.iloc[-21:-2].min())
    breakout_retest = 1.0 if r.low <= prior_hi + .15*atrv and r.close > prior_hi else -1.0 if r.high >= prior_lo - .15*atrv and r.close < prior_lo else 0.0
    return {
        "poc": poc, "value_low": value_low, "value_high": value_high,
        "profile_label": profile_label, "pressure_proxy": float(pressure),
        "swing_score": swing_score, "fib_score": fib_score,
        "atr_ratio": atr_ratio, "volatility_score": volatility_score,
        "session": session_name, "session_score": session_score,
        "breakout_retest": breakout_retest, "range_mid": mid,
    }


def quote_anchor_score(df, quote_price, advanced):
    """Re-evaluate current Quotex price location against Twelve Data levels."""
    if quote_price is None:
        return 0.0
    r = df.iloc[-1]
    atrv = max(safe_float(r.atr), 1e-12)
    components = [
        np.clip((float(quote_price)-safe_float(r.ema20))/atrv, -1, 1),
        np.clip((float(quote_price)-safe_float(r.ema50))/atrv, -1, 1),
        np.clip((float(quote_price)-advanced["range_mid"])/atrv, -1, 1),
        np.clip((float(quote_price)-advanced["poc"])/atrv, -1, 1),
    ]
    if pd.notna(r.get("vwap_proxy", np.nan)):
        components.append(float(np.clip((float(quote_price)-safe_float(r.vwap_proxy))/atrv, -1, 1)))
    return float(np.mean(components))


async def analyze_chart_screenshot(image_bytes, mime_type, symbol, tf):
    """Optional Gemini vision: extracts chart context; Twelve Data remains numerical source."""
    if not GEMINI_API_KEY:
        raise RuntimeError("Falta configurar GEMINI_API_KEY en Render para analizar capturas.")
    prompt = (
        "Analiza esta captura de un grÃ¡fico Forex como contexto visual secundario. "
        f"El usuario seleccionÃ³ {symbol} y {tf}. No inventes OHLC ni precios que no se lean. "
        "Devuelve SOLO JSON vÃ¡lido con estas claves: symbol_seen (string o null), timeframe_seen "
        "(string o null), visible_price (number o null), trend_bias (-1,0,1), candle_bias (-1,0,1), "
        "patterns (array de strings), support (number o null), resistance (number o null), "
        "chart_quality (0 a 1), notes (string). Si no puedes distinguir el grÃ¡fico, usa sesgos 0, "
        "chart_quality 0 y explica por quÃ©. No afirmes que un patrÃ³n es seguro."
    )
    payload = {"contents":[{"parts":[{"text":prompt},{"inline_data":{"mime_type":mime_type,"data":base64.b64encode(image_bytes).decode("ascii")}}]}],
               "generationConfig":{"temperature":0.1,"responseMimeType":"application/json"}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    timeout = aiohttp.ClientTimeout(total=35)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=payload) as response:
            data = await response.json(content_type=None)
            if response.status != 200:
                raise RuntimeError(f"Error de anÃ¡lisis visual (HTTP {response.status}).")
    try:
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw)
    except Exception as exc:
        raise RuntimeError("El anÃ¡lisis visual no devolviÃ³ JSON vÃ¡lido.") from exc
    for key in ("trend_bias", "candle_bias"):
        parsed[key] = int(np.clip(safe_float(parsed.get(key), 0), -1, 1))
    parsed["chart_quality"] = float(np.clip(safe_float(parsed.get("chart_quality"), 0), 0, 1))
    return parsed


# ============================== 45 STRATEGY BLOCKS ==============================
# Cada bloque devuelve -1 (bajista), 0 (neutral) o +1 (alcista).
# Se agrupan por familias para no contar varias veces la misma informaciÃ³n correlacionada.
def build_strategy_blocks(d, cndl, st, advanced=None):
    r, p = d.iloc[-1], d.iloc[-2]
    advanced = advanced or advanced_market_context(d)
    s = {}
    def put(name, value):
        value = safe_float(value, 0.0)
        s[name] = float(np.sign(value)) if value else 0.0
    # Tendencia (1-10)
    put("EMA 9/20", r.ema9-r.ema20)
    put("EMA 20/50", r.ema20-r.ema50)
    put("EMA 50/200", r.ema50-r.ema200)
    put("SMA 20/50", r.sma20-r.sma50)
    put("SMA 50/200", r.sma50-r.sma200)
    put("MACD cruce", r.macd-r.macd_signal)
    put("MACD histograma", r.macd_hist)
    put("ADX + DI", (r.pdi-r.mdi) if r.adx>=15 else 0)
    put("Ichimoku nube", (r.close-r.span_a) if r.close>r.span_b else (r.close-r.span_b))
    put("Heikin Ashi", r.ha_close-r.ha_open)
    # Impulso (11-19)
    put("RSI 7", r.rsi7-50)
    put("RSI 9", r.rsi9-50)
    put("RSI 14", r.rsi14-50)
    put("RSI 21", r.rsi21-50)
    put("EstocÃ¡stico", r.stochk-r.stochd)
    put("CCI", r.cci)
    put("Williams %R", r.wr+50)
    put("ROC 5/10", r.roc5+r.roc10)
    put("Momentum 10", r.mom10)
    # Ruptura / volatilidad (20-26)
    put("Donchian breakout", 1 if r.close>r.donhi else -1 if r.close<r.donlo else 0)
    put("Bollinger breakout", 1 if r.close>r.bbup else -1 if r.close<r.bblo else 0)
    put("Keltner breakout", 1 if r.close>r.keltup else -1 if r.close<r.keltlo else 0)
    put("BB squeeze", 1 if r.bbwidth < d.bbwidth.tail(50).quantile(.2) and r.close>p.high else -1 if r.bbwidth < d.bbwidth.tail(50).quantile(.2) and r.close<p.low else 0)
    put("ATR expansiÃ³n", np.sign(r.close-r.open) if r.atr>d.atr.tail(30).median() else 0)
    put("RegresiÃ³n pendiente", r.slope)
    put("Eficiencia direccional", (r.close-d.close.iloc[-11]) if r.eff>.25 else 0)
    # ReversiÃ³n (27-32)
    put("Bollinger reentrada", 1 if p.close<p.bblo and r.close>r.bblo else -1 if p.close>p.bbup and r.close<r.bbup else 0)
    put("RSI extremo", 1 if r.rsi14<30 else -1 if r.rsi14>70 else 0)
    put("Z-score", -r.zscore)
    put("Stoch extremo", 1 if r.stochk<20 and r.stochk>r.stochd else -1 if r.stochk>80 and r.stochk<r.stochd else 0)
    put("CCI extremo", 1 if r.cci<-100 else -1 if r.cci>100 else 0)
    put("Williams extremo", 1 if r.wr<-80 else -1 if r.wr>-20 else 0)
    # Velas / acciÃ³n del precio (33-39)
    put("Envolvente", 1 if cndl["bull_engulf"] else -1 if cndl["bear_engulf"] else 0)
    put("Pin bar", 1 if cndl["bull_pin"] else -1 if cndl["bear_pin"] else 0)
    put("Marubozu", 1 if cndl["bull_marubozu"] else -1 if cndl["bear_marubozu"] else 0)
    put("Tres velas", 1 if cndl["three_up"] else -1 if cndl["three_down"] else 0)
    put("Rechazo de nivel", 1 if st["sweep_lo"] else -1 if st["sweep_hi"] else 0)
    put("BOS estructura", 1 if st["bos_up"] else -1 if st["bos_dn"] else 0)
    put("FVG", 1 if st["bull_fvg"] else -1 if st["bear_fvg"] else 0)
    # Contexto (40-45)
    put("Oferta/demanda", 1 if st["demand"] and r.close>r.open else -1 if st["supply"] and r.close<r.open else 0)
    put("Premium/discount", 1 if st["discount"] else -1 if st["premium"] else 0)
    put("Volumen/OBV", np.sign(r.obv-d.obv.iloc[-6]) if "obv" in d and pd.notna(r.obv) and pd.notna(d.obv.iloc[-6]) else 0)
    put("VWAP proveedor", r.close-r.vwap_proxy if pd.notna(r.vwap_proxy) else 0)
    put("Cruce EMA pullback", 1 if r.ema9>r.ema20 and r.low<=r.ema20 and r.close>r.ema9 else -1 if r.ema9<r.ema20 and r.high>=r.ema20 and r.close<r.ema9 else 0)
    put("Divergencia RSI simple", 1 if d.close.iloc[-1]<d.close.iloc[-6] and r.rsi14>d.rsi14.iloc[-6]+3 else -1 if d.close.iloc[-1]>d.close.iloc[-6] and r.rsi14<d.rsi14.iloc[-6]-3 else 0)
    # Bloques ampliados: aproximaciones explÃ­citas, sin fingir datos que Forex spot no entrega.
    put("Perfil POC", r.close-advanced["poc"])
    put("Zona de valor", 1 if r.close>advanced["value_high"] else -1 if r.close<advanced["value_low"] else 0)
    put("PresiÃ³n de vela proxy", advanced["pressure_proxy"])
    put("Estructura HH-HL/LH-LL", advanced["swing_score"])
    put("Retroceso Fibonacci", advanced["fib_score"])
    put("Ruptura y retesteo", advanced["breakout_retest"])
    put("ExpansiÃ³n de volatilidad", advanced["volatility_score"])
    put("Impulso de sesiÃ³n", advanced["session_score"])
    return s

FAMILY_MAP = {
    "tendencia": ["EMA 9/20","EMA 20/50","EMA 50/200","SMA 20/50","SMA 50/200","MACD cruce","MACD histograma","ADX + DI","Ichimoku nube","Heikin Ashi"],
    "impulso": ["RSI 7","RSI 9","RSI 14","RSI 21","EstocÃ¡stico","CCI","Williams %R","ROC 5/10","Momentum 10"],
    "ruptura": ["Donchian breakout","Bollinger breakout","Keltner breakout","BB squeeze","ATR expansiÃ³n","RegresiÃ³n pendiente","Eficiencia direccional"],
    "reversion": ["Bollinger reentrada","RSI extremo","Z-score","Stoch extremo","CCI extremo","Williams extremo"],
    "price_action": ["Envolvente","Pin bar","Marubozu","Tres velas"],
    "estructura": ["Rechazo de nivel","BOS estructura","FVG","Oferta/demanda","Premium/discount"],
    "flujo": ["Volumen/OBV","VWAP proveedor","Cruce EMA pullback","Divergencia RSI simple"],
    "perfil": ["Perfil POC","Zona de valor"],
    "presion_velas": ["PresiÃ³n de vela proxy"],
    "estructura_avanzada": ["Estructura HH-HL/LH-LL","Retroceso Fibonacci","Ruptura y retesteo"],
    "volatilidad": ["ExpansiÃ³n de volatilidad"],
    "sesion": ["Impulso de sesiÃ³n"],
}

def family_scores(blocks):
    return {
        family: float(np.mean([blocks[k] for k in names]))
        for family, names in FAMILY_MAP.items()
    }

def mtf_score(frames):
    values = []
    for tf in ["M15","M5","M1"]:
        if tf not in frames:
            continue
        d = indicators(frames[tf])
        r = d.iloc[-1]
        vals = [np.sign(r.ema20-r.ema50), np.sign(r.macd_hist), np.sign(r.pdi-r.mdi)]
        values.append(float(np.mean(vals)))
    return float(np.mean(values)) if values else 0.0

def market_regime(r):
    if r.adx >= 25 and r.eff >= .25:
        return "TENDENCIA ALCISTA" if r.ema20 > r.ema50 else "TENDENCIA BAJISTA"
    if r.adx < 18 and r.atr/max(r.close,1e-12) < .0015:
        return "RANGO"
    if r.adx < 18:
        return "LATERAL"
    return "TRANSICIÃN"

def analyze_market(frames, tf, symbol, quotex_price=None, live_price=None, chart_context=None):
    d = indicators(frames[tf])
    r = d.iloc[-1]
    must = [r.close,r.ema20,r.ema50,r.rsi14,r.atr,r.macd_hist,r.adx,r.stochk,r.bbup,r.donhi]
    if any(pd.isna(x) for x in must):
        raise RuntimeError("Indicadores incompletos; no se fabricarÃ¡ una seÃ±al.")
    cndl, st = candle_data(d), structure_data(d)
    advanced = advanced_market_context(d)
    blocks = build_strategy_blocks(d,cndl,st,advanced)
    families = family_scores(blocks)
    families["temporalidades"] = mtf_score(frames)
    regime = market_regime(r)
    weights = {
        "tendencia":.14,"impulso":.12,"ruptura":.10,"reversion":.08,
        "price_action":.10,"estructura":.12,"flujo":.05,"temporalidades":.10,
        "perfil":.05,"presion_velas":.04,"estructura_avanzada":.07,
        "volatilidad":.07,"sesion":.03,
    }
    if regime.startswith("TENDENCIA"):
        weights["tendencia"] += .035; weights["ruptura"] += .025; weights["reversion"] -= .04
    elif regime in ("RANGO","LATERAL"):
        weights["reversion"] += .05; weights["tendencia"] -= .025; weights["ruptura"] -= .025
    total_w = sum(weights.values())
    weights = {k:v/total_w for k,v in weights.items()}
    base_signed = float(sum(families[k]*weights[k] for k in weights))

    # El precio manual siempre participa como ancla; su peso se reduce si los feeds difieren.
    quote = {"available":False,"quotex":quotex_price,"twelve":live_price,"diff":None,"pips":None,"anchor_used":False,"warning":None}
    if quotex_price is not None and live_price is not None:
        diff = abs(float(quotex_price)-float(live_price)); pips = diff/pip_size(symbol)
        quote.update({"available":True,"diff":diff,"pips":pips})
        quote["anchor_used"] = True
        if pips <= MAX_QUOTEX_DIFF_PIPS:
            quote["anchor_weight"] = .14
            quote["warning"] = "Cotizaciones dentro del margen configurado; precio Quotex incorporado al reanÃ¡lisis."
        else:
            quote["anchor_weight"] = .05
            quote["warning"] = f"Diferencia alta ({pips:.1f} pips); el precio Quotex influye con peso reducido porque las fuentes no coinciden bien."
    elif quotex_price is None:
        quote["warning"] = "No se proporcionÃ³ precio de Quotex; anÃ¡lisis basado en Twelve Data."
    else:
        quote["warning"] = "No se obtuvo el precio puntual de Twelve Data; no se puede validar el anclaje."

    if quotex_price is not None and not quote["anchor_used"]:
        quote["anchor_used"] = True
        quote["anchor_weight"] = .05
        quote["warning"] = "No se pudo comparar el precio puntual; el precio Quotex se usa con peso reducido."
    anchor = quote_anchor_score(d, quotex_price, advanced) if quote["anchor_used"] else 0.0
    chart_bias = 0.0
    screenshot_price = None
    screenshot_price_diff_pips = None
    chart_used = False
    chart_note = "No se recibiÃ³ captura del grÃ¡fico."
    if chart_context:
        seen_symbol = str(chart_context.get("symbol_seen") or "").upper().replace(" ", "").replace("-", "/")
        expected_symbol = symbol.upper().replace(" ", "")
        seen_tf = str(chart_context.get("timeframe_seen") or "").upper().replace(" ", "")
        symbol_match = not seen_symbol or seen_symbol.replace("/", "") == expected_symbol.replace("/", "")
        tf_match = not seen_tf or seen_tf == tf
        quality = safe_float(chart_context.get("chart_quality"), 0)
        screenshot_price = safe_float(chart_context.get("visible_price"), 0) or None
        if screenshot_price is not None and quotex_price is not None:
            screenshot_price_diff_pips = abs(screenshot_price-float(quotex_price))/pip_size(symbol)
            if screenshot_price_diff_pips > 3.0:
                quality = 0.0
                chart_note = f"Precio leÃ­do en captura difiere del precio escrito por {screenshot_price_diff_pips:.1f} pips; se descarta sesgo visual."
        if symbol_match and tf_match and quality >= .35:
            chart_bias = .55*safe_float(chart_context.get("trend_bias"),0) + .45*safe_float(chart_context.get("candle_bias"),0)
            chart_bias = float(np.clip(chart_bias,-1,1)); chart_used = True
            chart_note = str(chart_context.get("notes") or "Captura utilizada como confirmaciÃ³n visual secundaria.")[:220]
        elif not chart_note.startswith("Precio leÃ­do"):
            chart_note = "Captura no incorporada: par/temporalidad no coinciden o calidad visual insuficiente."

    components = [(base_signed,.78)]
    if quote["anchor_used"]: components.append((anchor,quote.get("anchor_weight",.05)))
    if chart_used: components.append((chart_bias,.08))
    final_signed = sum(value*weight for value,weight in components)/sum(weight for _,weight in components)
    direction = "CALL" if final_signed >= 0 else "PUT"
    side = 1 if direction == "CALL" else -1

    directional_families = [v*side for v in families.values()]
    agreeing = sum(1 for v in directional_families if v >= .12)
    disagreeing = sum(1 for v in directional_families if v <= -.12)
    active = [v for v in blocks.values() if v != 0]
    block_agree = sum(1 for v in active if v*side > 0)
    block_disagree = sum(1 for v in active if v*side < 0)
    family_consensus = agreeing/max(len(families),1)
    active_consensus = block_agree/max(block_agree+block_disagree,1)
    # Fuerza tÃ©cnica transparente; no es probabilidad de acierto ni se fija en 85/90.
    technical_strength = 50 + 45*(.55*abs(final_signed)+.30*family_consensus+.15*active_consensus)
    technical_strength = float(np.clip(technical_strength,50,95))
    support = [k for k,v in families.items() if v*side > .12]
    against = [k for k,v in families.items() if v*side < -.12]
    if technical_strength >= 78 and len(support) >= 7:
        quality = "CONFLUENCIA TÃCNICA ALTA"
    elif technical_strength >= 67:
        quality = "CONFLUENCIA TÃCNICA MODERADA"
    else:
        quality = "CONFLUENCIA TÃCNICA BAJA â direcciÃ³n elegida por balance comparativo"
    return {
        "direction":direction,"confidence":technical_strength,"quality":quality,
        "regime":regime,"families":families,"weights":weights,"blocks":blocks,
        "support":support,"against":against,"active_blocks":len(active),
        "block_agree":block_agree,"block_disagree":block_disagree,
        "price":float(r.close),"analysis_price":float(quotex_price if quotex_price is not None else (live_price if live_price is not None else r.close)),
        "quote":quote,"anchor_score":anchor,"chart_bias":chart_bias,"chart_used":chart_used,
        "chart_note":chart_note,"screenshot_price":screenshot_price,
        "screenshot_price_diff_pips":screenshot_price_diff_pips,
        "advanced":advanced,"structure":st,
        "rsi":float(r.rsi14),"adx":float(r.adx),"candle":cndl,
    }


# ============================== TELEGRAM UI ==============================
def pairs_keyboard(pairs):
    rows = [[InlineKeyboardButton(x,callback_data=f"PAIR:{x}") for x in pairs[i:i+2]]
            for i in range(0,len(pairs),2)]
    return InlineKeyboardMarkup(rows)

def timeframe_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("M1",callback_data="TF:M1"),InlineKeyboardButton("M5",callback_data="TF:M5")],
        [InlineKeyboardButton("Cancelar",callback_data="CANCEL")]
    ])

async def start(update:Update,context:ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("ð¤ BOT DE ANÃLISIS FOREX\n\nUsa /analizar para comenzar.\n/cancelar para detener el proceso.")

async def analizar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    try:
        await update.message.reply_text("ð Consultando los pares Forex disponibles...")
        pairs = await get_forex_pairs()
        USER_STATE[uid] = {"step":"pair"}
        await update.message.reply_text("Selecciona el par:",reply_markup=pairs_keyboard(pairs))
    except Exception as exc:
        logger.exception("Error cargando pares")
        await update.message.reply_text(f"â ï¸ No pude cargar los pares.\n{str(exc)[:250]}")

async def cancelar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    USER_STATE.pop(update.effective_user.id,None)
    await update.message.reply_text("Proceso cancelado. Usa /analizar para comenzar.")

def build_signal_message(symbol,tf,result):
    direction = result["direction"]
    is_call = direction == "CALL"
    color = "ð¢" if is_call else "ð´"
    time_text = next_candle_time(tf).strftime("%H:%M UTC")
    q = result["quote"]
    lines = [
        "ââââââââââââââââââ", "ð£ SEÃAL FOREX â REANÃLISIS DINÃMICO", "ââââââââââââââââââ", "",
        f"ð Par: {symbol}", f"â Temporalidad: {tf}",
        f"ð DIRECCIÃN: {color} {direction} ({'SUBE' if is_call else 'BAJA'})",
        f"â° PrÃ³xima vela: {time_text}", f"â ExpiraciÃ³n orientativa: {TIMEFRAMES[tf]['minutes']} minuto(s)", "",
        f"ð¯ Fuerza de confluencia tÃ©cnica: {result['confidence']:.0f}/100",
        f"ð Calidad: {result['quality']}",
        f"ð§  Bloques tÃ©cnicos: {len(result['blocks'])}",
        f"ð¤ Bloques activos a favor: {result['block_agree']}",
        f"âï¸ Familias a favor: {len(result['support'])}/{len(result['families'])}",
        f"ð Contexto: {result['regime']}",
    ]
    if q["quotex"] is not None:
        lines += ["",f"ð± Precio Quotex introducido: {api_price_format(symbol,q['quotex'])}"]
    if q["twelve"] is not None:
        lines += [f"ð± Precio puntual Twelve Data: {api_price_format(symbol,q['twelve'])}"]
    lines += [f"ð Precio usado como referencia: {api_price_format(symbol,result['analysis_price'])}",
              f"ð Diferencia entre fuentes: {q['pips']:.1f} pips" if q['pips'] is not None else "ð Diferencia entre fuentes: no disponible"]
    if q.get("warning"): lines.append("â ï¸ "+q["warning"])
    lines += ["", "ð§® REANÃLISIS DEL PRECIO", f"â¢ Influencia de ubicaciÃ³n del precio: {result['anchor_score']:+.2f}",
              f"â¢ Captura visual incorporada: {'SÃ­' if result['chart_used'] else 'No'}"]
    if result["screenshot_price"] is not None:
        lines.append(f"â¢ Precio leÃ­do en captura: {api_price_format(symbol,result['screenshot_price'])}")
    if result["screenshot_price_diff_pips"] is not None:
        lines.append(f"â¢ Diferencia captura/precio escrito: {result['screenshot_price_diff_pips']:.1f} pips")
    if result["chart_used"]: lines.append(f"â¢ Sesgo visual secundario: {result['chart_bias']:+.2f}")
    lines.append(f"â¢ Nota visual: {result['chart_note']}")
    lines += ["", "ð§  FAMILIAS A FAVOR", ", ".join(result['support'][:8]) if result['support'] else "La direcciÃ³n se eligiÃ³ por comparaciÃ³n, con pocas familias a favor."]
    lines += ["", "â ï¸ FAMILIAS EN CONTRA", ", ".join(result['against'][:8]) if result['against'] else "Sin contradicciones fuertes detectadas."]
    adv=result["advanced"]
    lines += ["", "ð¬ BLOQUES ADICIONALES", f"â¢ Perfil de precio: POC {api_price_format(symbol,adv['poc'])} ({adv['profile_label']})",
              f"â¢ PresiÃ³n de velas (proxy): {adv['pressure_proxy']:+.2f} â no es order flow real",
              f"â¢ Estructura de swings: {adv['swing_score']:+.2f}", f"â¢ Volatilidad ATR relativa: {adv['atr_ratio']:.2f}x",
              f"â¢ SesiÃ³n aproximada: {adv['session']}", f"â¢ RSI: {result['rsi']:.1f} | ADX: {result['adx']:.1f}"]
    lines += ["", "La fuerza mostrada mide confluencia tÃ©cnica, no probabilidad de ganar. Forex spot no ofrece volumen centralizado; los proxies no son datos reales de order flow. Twelve Data y Quotex pueden tener spreads y cotizaciones distintos."
    ]
    return "\n".join(lines)


async def run_analysis_and_send(message,symbol,tf,quotex_price=None,chart_context=None):
    status = await message.reply_text(f"â³ Analizando {symbol} {tf}: bloques tÃ©cnicos ampliados, precio Quotex y temporalidades...")
    try:
        frames_task = get_analysis_frames(symbol)
        price_task = get_live_twelve_price(symbol)
        frames_result, price_result = await asyncio.gather(frames_task,price_task,return_exceptions=True)
        if isinstance(frames_result,Exception):
            raise frames_result
        live_price = None if isinstance(price_result,Exception) else price_result
        if isinstance(price_result,Exception):
            logger.warning("Precio live no disponible: %s",price_result)
        if tf not in frames_result:
            raise RuntimeError(f"No hay velas suficientes para {tf}.")
        result = analyze_market(frames_result,tf,symbol,quotex_price,live_price,chart_context)
        await message.reply_text(build_signal_message(symbol,tf,result))
    except Exception as exc:
        logger.exception("Error analizando %s %s",symbol,tf)
        await message.reply_text(f"â ï¸ No se pudo completar el anÃ¡lisis; no se inventarÃ¡ una entrada.\n{str(exc)[:250]}")
    finally:
        try:
            await status.delete()
        except Exception:
            pass

async def quote_price_handler(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    state = USER_STATE.get(uid)
    if not state or state.get("step") != "quotex_price":
        return
    raw = (update.message.text or "").strip().replace(",",".")
    try:
        price = float(raw)
        if not math.isfinite(price) or price <= 0:
            raise ValueError
    except ValueError:
        await update.message.reply_text("Escribe solo el precio actual de Quotex. Ejemplo: 1.08395")
        return
    state.update({"step":"quotex_screenshot","quotex_price":price})
    USER_STATE[uid] = state
    keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("Continuar sin captura",callback_data="IMG:SKIP")],
                                     [InlineKeyboardButton("Cancelar",callback_data="CANCEL")]])
    await update.message.reply_text(
        f"Precio Quotex recibido: {api_price_format(state['symbol'],price)}\n\n"
        "Ahora envÃ­ame una CAPTURA del grÃ¡fico de Quotex donde se vea el par y las velas. "
        "La captura serÃ¡ una confirmaciÃ³n visual secundaria; Twelve Data seguirÃ¡ aportando los cÃ¡lculos numÃ©ricos.",
        reply_markup=keyboard)

async def screenshot_handler(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    state = USER_STATE.get(uid)
    if not state or state.get("step") != "quotex_screenshot":
        return
    if not update.message.photo:
        await update.message.reply_text("EnvÃ­ame la captura como imagen o pulsa Continuar sin captura.")
        return
    lock = get_user_lock(uid)
    if lock.locked():
        await update.message.reply_text("Ya tienes un anÃ¡lisis en curso.")
        return
    async with lock:
        status = await update.message.reply_text("ð¼ï¸ Revisando la captura y combinÃ¡ndola con los datos numÃ©ricos...")
        chart_context = None
        try:
            photo = update.message.photo[-1]
            telegram_file = await context.bot.get_file(photo.file_id)
            image_bytes = bytes(await telegram_file.download_as_bytearray())
            chart_context = await analyze_chart_screenshot(image_bytes,"image/jpeg",state["symbol"],state["timeframe"])
        except Exception as exc:
            logger.warning("No se pudo analizar la captura: %s",exc)
            await update.message.reply_text(f"â ï¸ No pude incorporar la captura: {str(exc)[:180]}\nContinuarÃ© con el precio que escribiste y las velas de Twelve Data.")
        USER_STATE.pop(uid,None)
        await run_analysis_and_send(update.message,state["symbol"],state["timeframe"],state.get("quotex_price"),chart_context)
        try: await status.delete()
        except Exception: pass

async def button_handler(update:Update,context:ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    uid = query.from_user.id
    await query.answer()
    if query.data == "CANCEL":
        USER_STATE.pop(uid,None)
        await query.edit_message_text("Proceso cancelado. Usa /analizar.")
        return
    if query.data.startswith("PAIR:"):
        symbol = query.data.split(":",1)[1]
        state = USER_STATE.get(uid)
        if not state or state.get("step")!="pair" or symbol not in PAIR_CACHE:
            await query.edit_message_text("SelecciÃ³n vencida o no vÃ¡lida. Usa /analizar.")
            return
        USER_STATE[uid] = {"step":"timeframe","symbol":symbol}
        await query.edit_message_text(f"Par seleccionado: {symbol}\n\nElige la temporalidad:",reply_markup=timeframe_keyboard())
        return
    if query.data == "IMG:SKIP":
        state = USER_STATE.get(uid)
        if not state or state.get("step") != "quotex_screenshot":
            await query.edit_message_text("La selecciÃ³n expirÃ³. Usa /analizar.")
            return
        USER_STATE.pop(uid,None)
        lock = get_user_lock(uid)
        if lock.locked():
            await query.edit_message_text("Ya tienes un anÃ¡lisis en curso.")
            return
        async with lock:
            await query.edit_message_text("â³ Analizando precio Quotex y velas de Twelve Data sin captura...")
            await run_analysis_and_send(query.message,state["symbol"],state["timeframe"],state.get("quotex_price"),None)
        return
    if query.data.startswith("TF:"):
        tf = query.data.split(":",1)[1]
        state = USER_STATE.get(uid)
        if not state or state.get("step")!="timeframe":
            await query.edit_message_text("La selecciÃ³n expirÃ³. Usa /analizar.")
            return
        if tf not in ("M1","M5"):
            await query.edit_message_text("Temporalidad no vÃ¡lida. Usa M1 o M5.")
            return
        USER_STATE[uid] = {"step":"quotex_price","symbol":state["symbol"],"timeframe":tf}
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("Continuar sin comparar",callback_data="QPX:SKIP")],
            [InlineKeyboardButton("Cancelar",callback_data="CANCEL")]
        ])
        await query.edit_message_text(
            f"Par: {state['symbol']} | Temporalidad: {tf}\n\n"
            "Escribe el precio ACTUAL que ves en Quotex para comparar las cotizaciones.\n"
            "Ejemplo: 1.08395\n\nSi no lo tienes, pulsa Continuar sin comparar para analizar solo con Twelve Data.",
            reply_markup=keyboard
        )
        return
    if query.data == "QPX:SKIP":
        state = USER_STATE.get(uid)
        if not state or state.get("step")!="quotex_price":
            await query.edit_message_text("La selecciÃ³n expirÃ³. Usa /analizar.")
            return
        USER_STATE.pop(uid,None)
        lock = get_user_lock(uid)
        if lock.locked():
            await query.edit_message_text("Ya tienes un anÃ¡lisis en curso.")
            return
        async with lock:
            await query.edit_message_text("â³ Analizando sin comparaciÃ³n manual de Quotex...")
            await run_analysis_and_send(query.message,state["symbol"],state["timeframe"],None)

async def error_handler(update,context):
    logger.error("Error no controlado: %s",context.error,exc_info=context.error)


# ============================== RENDER HEALTH SERVER ==============================
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/","/health","/healthz"):
            self.send_response(404)
            self.end_headers()
            return
        body = b'{"status":"ok","service":"forex-telegram-bot"}'
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self,*args):
        return

def start_health_server():
    port = int(os.environ.get("PORT","10000"))
    server = ThreadingHTTPServer(("0.0.0.0",port),HealthHandler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    logger.info("Servidor HTTP activo en puerto %s",port)
    return server

def main():
    server = start_health_server()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start",start))
    app.add_handler(CommandHandler("analizar",analizar))
    app.add_handler(CommandHandler("cancelar",cancelar))
    app.add_handler(CallbackQueryHandler(button_handler))
    app.add_handler(MessageHandler(filters.PHOTO, screenshot_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND,quote_price_handler))
    app.add_error_handler(error_handler)
    logger.info("Bot Forex iniciado.")
    try:
        app.run_polling(drop_pending_updates=True)
    finally:
        server.shutdown()
        server.server_close()

if __name__ == "__main__":
    main()

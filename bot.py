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
    "M10": {"api": None, "minutes": 10},  # se construye agrupando dos velas M5 cerradas
    "M15": {"api": "15min", "minutes": 15},  # contexto interno
}
MIN_CANDLES = 220  # permite calcular SMA200 con margen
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
            try:
                data = await response.json(content_type=None)
            except Exception as exc:
                raise RuntimeError("Twelve Data devolvi\u00f3 una respuesta no v\u00e1lida.") from exc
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
        raise RuntimeError("Twelve Data no confirm\u00f3 ninguno de los pares configurados.")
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
        raise RuntimeError("La respuesta de velas est\u00e1 incompleta.")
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
        raise RuntimeError("Se recibieron precios no v\u00e1lidos.")
    if (df.high < df[["open", "close", "low"]].max(axis=1)).any():
        raise RuntimeError("Hay velas OHLC inconsistentes (m\u00e1ximo).")
    if (df.low > df[["open", "close", "high"]].min(axis=1)).any():
        raise RuntimeError("Hay velas OHLC inconsistentes (m\u00ednimo).")
    return df.tail(outputsize).copy()

async def get_analysis_frames(symbol):
    # Twelve Data no publica intervalo 10min; M10 se sintetiza con dos velas M5 cerradas.
    labels = {"M1": "1min", "M5": "5min", "M15": "15min"}
    tasks = {tf: get_candles(symbol, interval) for tf, interval in labels.items()}
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    frames = {}
    for tf, result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.warning("No se obtuvo %s: %s", tf, result)
        else:
            frames[tf] = result
    if "M5" in frames:
        five = frames["M5"]
        agg = five.resample("10min", label="left", closed="left", origin="start_day").agg({
            "open": "first", "high": "max", "low": "min", "close": "last",
            **({"volume": "sum"} if "volume" in five.columns else {})
        }).dropna(subset=["open", "high", "low", "close"])
        agg = agg[agg.index + pd.Timedelta(minutes=10) <= pd.Timestamp(utc_now())]
        if len(agg) >= MIN_CANDLES:
            frames["M10"] = agg.tail(MAX_CANDLES).copy()
        else:
            logger.warning("M10 sintetizado con %s velas completas; se requieren %s.", len(agg), MIN_CANDLES)
    if not frames:
        raise RuntimeError("No se pudieron descargar velas.")
    return frames

async def get_live_twelve_price(symbol):
    data = await api_get("price", {"symbol": symbol})
    price = safe_float(data.get("price")) if isinstance(data, dict) else 0
    if price <= 0:
        raise RuntimeError("Twelve Data no devolvi\u00f3 un precio v\u00e1lido.")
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

def indicators(df, config=None):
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
    # Indicadores adaptativos: par\u00e1metros elegidos por temporalidad y r\u00e9gimen actual.
    if config:
        ef, es = config["ema_fast"], config["ema_slow"]
        rp, ap = config["rsi_period"], config["atr_period"]
        mf, ms, mg = config["macd_fast"], config["macd_slow"], config["macd_signal"]
        bp, bstd = config["bb_period"], config["bb_deviations"]
        dp, xp = config["donchian_period"], config["adx_period"]
        d["adaptive_ema_fast"] = c.ewm(span=ef, adjust=False).mean()
        d["adaptive_ema_slow"] = c.ewm(span=es, adjust=False).mean()
        d["adaptive_rsi"] = rsi(c, rp)
        d["adaptive_atr"] = atr(d, ap)
        amf, ams = c.ewm(span=mf, adjust=False).mean(), c.ewm(span=ms, adjust=False).mean()
        d["adaptive_macd"] = amf-ams
        d["adaptive_macd_signal"] = d.adaptive_macd.ewm(span=mg, adjust=False).mean()
        d["adaptive_macd_hist"] = d.adaptive_macd-d.adaptive_macd_signal
        amid, asd = c.rolling(bp).mean(), c.rolling(bp).std(ddof=0)
        d["adaptive_bb_mid"] = amid
        d["adaptive_bb_up"] = amid+bstd*asd
        d["adaptive_bb_low"] = amid-bstd*asd
        d["adaptive_don_hi"] = h.rolling(dp).max().shift(1)
        d["adaptive_don_low"] = l.rolling(dp).min().shift(1)
        apdi, amdi, aadx = adx_calc(d, xp)
        d["adaptive_pdi"], d["adaptive_mdi"], d["adaptive_adx"] = apdi, amdi, aadx
    return d.replace([np.inf, -np.inf], np.nan)


# ============================== ADAPTIVE INDICATOR CONFIGURATION ==============================
def select_indicator_configuration(raw_df, symbol, tf):
    """Selects a transparent rule-based profile; it is not a trained optimizer."""
    base = indicators(raw_df)
    r = base.iloc[-1]
    regime = market_regime(r)
    atr_series = base.atr.dropna().tail(80)
    atr_median = float(atr_series.median()) if len(atr_series) else max(safe_float(r.atr), 1e-12)
    atr_ratio = safe_float(r.atr) / max(atr_median, 1e-12)
    if tf == "M1":
        profile = {"ema_fast":5,"ema_slow":18,"rsi_period":7,"macd_fast":8,"macd_slow":21,"macd_signal":5,
                   "bb_period":18,"bb_deviations":1.8,"atr_period":10,"adx_period":10,"donchian_period":12}
    elif tf == "M5":
        profile = {"ema_fast":8,"ema_slow":21,"rsi_period":9,"macd_fast":10,"macd_slow":24,"macd_signal":7,
                   "bb_period":20,"bb_deviations":2.0,"atr_period":14,"adx_period":14,"donchian_period":20}
    else:  # M10
        profile = {"ema_fast":9,"ema_slow":26,"rsi_period":14,"macd_fast":12,"macd_slow":26,"macd_signal":9,
                   "bb_period":22,"bb_deviations":2.0,"atr_period":14,"adx_period":14,"donchian_period":24}
    if regime in ("RANGO", "LATERAL"):
        profile.update({"ema_fast":max(5, profile["ema_fast"]-1), "ema_slow":max(profile["ema_slow"], 30),
                        "rsi_period":max(9, profile["rsi_period"]), "bb_period":22,
                        "bb_deviations":2.0, "donchian_period":max(20, profile["donchian_period"])})
    elif regime.startswith("TENDENCIA"):
        profile.update({"ema_fast":max(8, profile["ema_fast"]), "ema_slow":max(21, profile["ema_slow"]),
                        "macd_fast":12 if tf != "M1" else 8, "macd_slow":26 if tf != "M1" else 21,
                        "macd_signal":9 if tf != "M1" else 5})
    if atr_ratio >= 1.25:
        profile["bb_deviations"] = 2.2
        profile["atr_period"] = max(14, profile["atr_period"])
    elif atr_ratio <= .80:
        profile["bb_deviations"] = 1.8
    if symbol.endswith("/JPY"):
        # JPY cotiza con otra escala; se conserva la estructura de per\u00edodos y se evita
        # cualquier ajuste de precio fijo dependiente de pips.
        profile["donchian_period"] = max(profile["donchian_period"], 14)
    profile["rsi_oversold"] = 25 if regime.startswith("TENDENCIA") else 30
    profile["rsi_overbought"] = 75 if regime.startswith("TENDENCIA") else 70
    profile["regime"] = regime
    profile["atr_ratio"] = float(atr_ratio)
    profile["volatility_state"] = "ALTA" if atr_ratio >= 1.25 else "BAJA" if atr_ratio <= .80 else "NORMAL"
    profile["selection_reason"] = f"Perfil {tf}; r\u00e9gimen {regime}; volatilidad relativa {atr_ratio:.2f}x; par {symbol}."
    return profile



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
        profile_label = "distribuci\u00f3n de velas (TPO/proxy; no volumen real)"
    else:
        weights = None
        profile_label = "distribuci\u00f3n de velas (TPO/proxy; no volumen real)"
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
    session_name = " + ".join(sessions) if sessions else "Transici\u00f3n / baja actividad"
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



def short_term_activity_context(df):
    """Actividad M1/M5, aceleraci\u00f3n y detecci\u00f3n de falsas rupturas en velas cerradas."""
    if len(df) < 30:
        raise RuntimeError("Se necesitan al menos 30 velas para analizar actividad r\u00e1pida.")
    x=df.copy(); r,p=x.iloc[-1],x.iloc[-2]
    atrv=max(safe_float(r.atr),1e-12); rng=max(float(r.high-r.low),1e-12)
    body=float(r.close-r.open); body_ratio=abs(body)/rng
    upper=float(r.high-max(r.open,r.close))/rng
    lower=float(min(r.open,r.close)-r.low)/rng
    prior_hi=float(x.high.iloc[-13:-1].max()); prior_lo=float(x.low.iloc[-13:-1].min())
    false_up=bool(r.high>prior_hi and r.close<prior_hi)
    false_down=bool(r.low<prior_lo and r.close>prior_lo)
    confirmed_up=bool(r.close>prior_hi+.06*atrv and body>0 and body_ratio>=.52)
    confirmed_down=bool(r.close<prior_lo-.06*atrv and body<0 and body_ratio>=.52)
    recent_false_up=recent_false_down=False
    for j in range(max(12,len(x)-5),len(x)-1):
        row=x.iloc[j]; hi=float(x.high.iloc[max(0,j-12):j].max()); lo=float(x.low.iloc[max(0,j-12):j].min())
        recent_false_up |= bool(row.high>hi and row.close<hi)
        recent_false_down |= bool(row.low<lo and row.close>lo)
    move1=float(r.close-x.close.iloc[-2])/atrv
    move3=float(r.close-x.close.iloc[-4])/atrv
    move5=float(r.close-x.close.iloc[-6])/atrv
    velocity=float(np.clip(.50*move1+.30*(move3/3)+.20*(move5/5),-1,1))
    avg_range=float((x.high-x.low).iloc[-21:-1].median())
    expansion=rng/max(avg_range,1e-12)
    exhaustion_top=bool(upper>=.48 and body_ratio<=.38 and r.close<=r.low+.62*rng)
    exhaustion_bottom=bool(lower>=.48 and body_ratio<=.38 and r.close>=r.low+.38*rng)
    ref_hi=float(x.high.iloc[-13:-2].max()); ref_lo=float(x.low.iloc[-13:-2].min())
    failed_up=bool(p.close>ref_hi and r.close<ref_hi)
    failed_down=bool(p.close<ref_lo and r.close>ref_lo)
    diffs=x.close.diff().tail(3).to_numpy(dtype=float)
    burst_up=bool(np.all(diffs>0) and move3>.35)
    burst_down=bool(np.all(diffs<0) and move3<-.35)
    return {"false_break_up":false_up,"false_break_down":false_down,
      "recent_false_up":bool(recent_false_up),"recent_false_down":bool(recent_false_down),
      "confirmed_break_up":confirmed_up,"confirmed_break_down":confirmed_down,
      "failed_followthrough_up":failed_up,"failed_followthrough_down":failed_down,
      "exhaustion_top":exhaustion_top,"exhaustion_bottom":exhaustion_bottom,
      "velocity":velocity,"move_1_atr":move1,"move_3_atr":move3,"move_5_atr":move5,
      "range_expansion":expansion,"activity_level":float(np.clip((expansion-1)/1.5,0,1)),
      "body_ratio":body_ratio,"upper_wick_ratio":upper,"lower_wick_ratio":lower,
      "burst_up":burst_up,"burst_down":burst_down}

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
    """Gemini solo aporta lectura visual secundaria y validada."""
    if not GEMINI_API_KEY:
        raise RuntimeError("Falta GEMINI_API_KEY; continuar\u00e9 con el an\u00e1lisis num\u00e9rico.")
    if mime_type not in ("image/jpeg", "image/png", "image/webp"):
        raise RuntimeError("Formato de imagen no compatible. Usa JPG, PNG o WEBP.")
    prompt = (
        "Analiza esta captura de un gr\u00e1fico Forex como evidencia visual secundaria. "
        f"El usuario eligi\u00f3 {symbol} y {tf}. Lee solo texto/precios realmente visibles. "
        "No supongas el par ni la temporalidad si no se distinguen. "
        "Devuelve SOLO JSON: symbol_seen, timeframe_seen, visible_price, trend_bias, "
        "candle_bias, patterns, support, resistance, chart_quality, notes. "
        "symbol_seen/timeframe_seen deben ser null si no son legibles; visible_price "
        "num\u00e9rico o null; trend_bias/candle_bias entre -1 y 1; chart_quality 0 a 1. "
        "Si hay duda, usa calidad 0 y sesgos 0. No afirmes certeza."
    )
    payload = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode("ascii")}}
        ]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    timeout = aiohttp.ClientTimeout(total=35)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=payload) as response:
            data = await response.json(content_type=None)
            if response.status != 200:
                detail = data.get("error", {}).get("message", "Error del servicio visual") if isinstance(data, dict) else "Error del servicio visual"
                raise RuntimeError(f"Gemini HTTP {response.status}: {str(detail)[:160]}")
    try:
        raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(raw)
    except Exception as exc:
        raise RuntimeError("Gemini no devolvi\u00f3 una lectura estructurada v\u00e1lida.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("La lectura visual no tiene el formato esperado.")
    for key in ("trend_bias", "candle_bias"):
        parsed[key] = float(np.clip(safe_float(parsed.get(key), 0), -1, 1))
    parsed["chart_quality"] = float(np.clip(safe_float(parsed.get("chart_quality"), 0), 0, 1))
    parsed["visible_price"] = safe_float(parsed.get("visible_price"), 0) or None
    parsed["symbol_seen"] = str(parsed.get("symbol_seen") or "").strip().upper()
    parsed["timeframe_seen"] = str(parsed.get("timeframe_seen") or "").strip().upper()
    parsed["notes"] = str(parsed.get("notes") or "")[:220]
    return parsed


# ============================== STRATEGY BLOCKS ==============================
# Cada bloque devuelve -1 (bajista), 0 (neutral) o +1 (alcista).
# Se agrupan por familias para no contar varias veces la misma informaci\u00f3n correlacionada.
def build_strategy_blocks(d, cndl, st, advanced=None, config=None):
    r, p = d.iloc[-1], d.iloc[-2]
    advanced = advanced or advanced_market_context(d)
    fast = short_term_activity_context(d)
    s = {}
    atr_ref = max(safe_float(r.atr), 1e-12)
    # Umbrales anti-ruido: una diferencia m\u00ednima no debe convertirse en un voto completo.
    price_deadzone = atr_ref * 0.015
    deadzones = {
        "EMA 9/20": price_deadzone, "EMA 20/50": price_deadzone,
        "EMA 50/200": price_deadzone, "SMA 20/50": price_deadzone,
        "SMA 50/200": price_deadzone, "MACD cruce": price_deadzone * 0.20,
        "MACD histograma": price_deadzone * 0.20, "Ichimoku nube": price_deadzone,
        "Heikin Ashi": price_deadzone, "Momentum 10": price_deadzone,
        "Regresi\u00f3n pendiente": price_deadzone / 20, "Perfil POC": atr_ref * 0.04,
        "VWAP proveedor": atr_ref * 0.025, "Cruce EMA pullback": 0.0,
        "RSI 7": 2.0, "RSI 9": 2.0, "RSI 14": 2.0, "RSI 21": 2.0,
        "Estoc\u00e1stico": 3.0, "CCI": 20.0, "Williams %R": 4.0,
        "ROC 5/10": 0.025, "Z-score": 0.20,
        "Presi\u00f3n de vela proxy": 0.08, "Impulso de sesi\u00f3n": 0.08,
        "Velocidad 1-3-5 velas": 0.08,
    }
    def put(name, value):
        value = safe_float(value, 0.0)
        threshold = deadzones.get(name, 0.0)
        s[name] = 0.0 if abs(value) <= threshold else float(np.sign(value))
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
    put("Estoc\u00e1stico", r.stochk-r.stochd)
    put("CCI", r.cci)
    put("Williams %R", r.wr+50)
    put("ROC 5/10", r.roc5+r.roc10)
    put("Momentum 10", r.mom10)
    # Ruptura / volatilidad (20-26)
    put("Donchian breakout", 1 if r.close>r.donhi else -1 if r.close<r.donlo else 0)
    put("Bollinger breakout", 1 if r.close>r.bbup else -1 if r.close<r.bblo else 0)
    put("Keltner breakout", 1 if r.close>r.keltup else -1 if r.close<r.keltlo else 0)
    put("BB squeeze", 1 if r.bbwidth < d.bbwidth.tail(50).quantile(.2) and r.close>p.high else -1 if r.bbwidth < d.bbwidth.tail(50).quantile(.2) and r.close<p.low else 0)
    put("ATR expansi\u00f3n", np.sign(r.close-r.open) if r.atr>d.atr.tail(30).median() else 0)
    put("Regresi\u00f3n pendiente", r.slope)
    put("Eficiencia direccional", (r.close-d.close.iloc[-11]) if r.eff>.25 else 0)
    # Reversi\u00f3n (27-32)
    put("Bollinger reentrada", 1 if p.close<p.bblo and r.close>r.bblo else -1 if p.close>p.bbup and r.close<r.bbup else 0)
    put("RSI extremo", 1 if r.rsi14<30 else -1 if r.rsi14>70 else 0)
    put("Z-score", -r.zscore)
    put("Stoch extremo", 1 if r.stochk<20 and r.stochk>r.stochd else -1 if r.stochk>80 and r.stochk<r.stochd else 0)
    put("CCI extremo", 1 if r.cci<-100 else -1 if r.cci>100 else 0)
    put("Williams extremo", 1 if r.wr<-80 else -1 if r.wr>-20 else 0)
    # Velas / acci\u00f3n del precio (33-39)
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
    # Bloques ampliados: aproximaciones expl\u00edcitas, sin fingir datos que Forex spot no entrega.
    put("Perfil POC", r.close-advanced["poc"])
    put("Zona de valor", 1 if r.close>advanced["value_high"] else -1 if r.close<advanced["value_low"] else 0)
    put("Presi\u00f3n de vela proxy", advanced["pressure_proxy"])
    put("Estructura HH-HL/LH-LL", advanced["swing_score"])
    put("Retroceso Fibonacci", advanced["fib_score"])
    put("Ruptura y retesteo", advanced["breakout_retest"])
    put("Expansi\u00f3n de volatilidad", advanced["volatility_score"])
    put("Impulso de sesi\u00f3n", advanced["session_score"])
    put("Velocidad 1-3-5 velas", fast["velocity"])
    put("Racha impulsiva corta", 1 if fast["burst_up"] else -1 if fast["burst_down"] else 0)
    put("Expansi\u00f3n intrabar", np.sign(r.close-r.open) if fast["range_expansion"]>=1.45 and fast["body_ratio"]>=.48 else 0)
    put("Falsa ruptura alcista", -1 if fast["false_break_up"] or fast["recent_false_up"] else 0)
    put("Falsa ruptura bajista", 1 if fast["false_break_down"] or fast["recent_false_down"] else 0)
    put("Ruptura sin seguimiento alcista", -1 if fast["failed_followthrough_up"] else 0)
    put("Ruptura sin seguimiento bajista", 1 if fast["failed_followthrough_down"] else 0)
    put("Trampa de mecha superior", -1 if fast["exhaustion_top"] else 0)
    put("Trampa de mecha inferior", 1 if fast["exhaustion_bottom"] else 0)
    put("Ruptura confirmada alcista", 1 if fast["confirmed_break_up"] else 0)
    put("Ruptura confirmada bajista", -1 if fast["confirmed_break_down"] else 0)
    if config:
        put("EMA adaptativa r\u00e1pida/lenta", r.adaptive_ema_fast-r.adaptive_ema_slow)
        put("RSI adaptativo", r.adaptive_rsi-50)
        put("RSI adaptativo extremo", 1 if r.adaptive_rsi<config["rsi_oversold"] else -1 if r.adaptive_rsi>config["rsi_overbought"] else 0)
        put("MACD adaptativo", r.adaptive_macd_hist)
        put("ADX/DI adaptativo", (r.adaptive_pdi-r.adaptive_mdi) if r.adaptive_adx>=15 else 0)
        put("Bandas adaptativas", 1 if r.close>r.adaptive_bb_up else -1 if r.close<r.adaptive_bb_low else 0)
        put("Canal adaptativo", 1 if r.close>r.adaptive_don_hi else -1 if r.close<r.adaptive_don_low else 0)
        put("ATR adaptativo", np.sign(r.close-r.open) if r.adaptive_atr>d.adaptive_atr.tail(30).median() else 0)
    return s


def build_extra_strategy_blocks(d, cndl, st, advanced=None, fast=None):
    """
    25 reglas adicionales agrupadas por familia.
    Son reglas deterministas para evaluaci\u00f3n; no son 25 votos estad\u00edsticamente independientes.
    """
    r, p = d.iloc[-1], d.iloc[-2]
    advanced = advanced or advanced_market_context(d)
    fast = fast or short_term_activity_context(d)
    out = {}

    def v(name, value):
        out[name] = float(np.sign(safe_float(value, 0.0)))

    # 1-5: tendencia y continuaci\u00f3n
    v("Estrategia EMA 9/21 pullback",
      1 if r.ema9 > r.ema21 and r.low <= r.ema21 and r.close > r.ema9 else
      -1 if r.ema9 < r.ema21 and r.high >= r.ema21 and r.close < r.ema9 else 0)
    v("Estrategia triple EMA",
      1 if r.ema9 > r.ema21 > r.ema50 else -1 if r.ema9 < r.ema21 < r.ema50 else 0)
    v("Estrategia SuperTrend proxy",
      1 if r.close > r.ema20 + 1.5*r.atr and r.ema20 > r.ema50 else
      -1 if r.close < r.ema20 - 1.5*r.atr and r.ema20 < r.ema50 else 0)
    v("Estrategia MACD con EMA",
      1 if r.macd > r.macd_signal and r.ema9 > r.ema20 else
      -1 if r.macd < r.macd_signal and r.ema9 < r.ema20 else 0)
    v("Estrategia ADX continuacion",
      (r.pdi-r.mdi) if r.adx >= 20 else 0)

    # 6-10: ruptura y expansi\u00f3n
    v("Estrategia RSI pullback tendencia",
      1 if r.ema20 > r.ema50 and 45 <= r.rsi14 <= 62 and r.rsi14 > p.rsi14 else
      -1 if r.ema20 < r.ema50 and 38 <= r.rsi14 <= 55 and r.rsi14 < p.rsi14 else 0)
    v("Estrategia squeeze breakout",
      1 if r.bbwidth <= d.bbwidth.tail(50).quantile(.25) and r.close > p.high else
      -1 if r.bbwidth <= d.bbwidth.tail(50).quantile(.25) and r.close < p.low else 0)
    v("Estrategia Donchian ruptura",
      1 if r.close > r.donhi else -1 if r.close < r.donlo else 0)
    v("Estrategia Keltner ruptura",
      1 if r.close > r.keltup and r.macd_hist > 0 else
      -1 if r.close < r.keltlo and r.macd_hist < 0 else 0)
    v("Estrategia expansion ATR",
      np.sign(r.close-r.open) if r.atr > d.atr.tail(30).median()*1.2 else 0)

    # 11-15: reversi\u00f3n a la media, s\u00f3lo como hip\u00f3tesis de giro
    v("Estrategia Bollinger RSI",
      1 if r.close < r.bblo and r.rsi14 < 35 and r.close > r.open else
      -1 if r.close > r.bbup and r.rsi14 > 65 and r.close < r.open else 0)
    v("Estrategia Estocastico giro",
      1 if r.stochk < 20 and r.stochk > r.stochd else
      -1 if r.stochk > 80 and r.stochk < r.stochd else 0)
    v("Estrategia CCI extremo",
      1 if r.cci < -100 and r.close > r.open else
      -1 if r.cci > 100 and r.close < r.open else 0)
    v("Estrategia Williams giro",
      1 if r.wr < -80 and r.close > r.open else
      -1 if r.wr > -20 and r.close < r.open else 0)
    v("Estrategia ZScore retorno",
      -r.zscore if abs(safe_float(r.zscore)) >= 1.8 and abs(safe_float(r.zscore)) <= 3.5 else 0)

    # 16-20: acci\u00f3n del precio
    v("Estrategia engulfing en zona",
      1 if cndl.get("bull_engulf") and (st.get("demand") or st.get("sweep_lo")) else
      -1 if cndl.get("bear_engulf") and (st.get("supply") or st.get("sweep_hi")) else 0)
    v("Estrategia pinbar en zona",
      1 if cndl.get("bull_pin") and (st.get("demand") or st.get("sweep_lo")) else
      -1 if cndl.get("bear_pin") and (st.get("supply") or st.get("sweep_hi")) else 0)
    v("Estrategia inside bar ruptura",
      1 if p.high < d.high.iloc[-3] and p.low > d.low.iloc[-3] and r.close > p.high else
      -1 if p.high < d.high.iloc[-3] and p.low > d.low.iloc[-3] and r.close < p.low else 0)
    v("Estrategia reversal tres velas",
      1 if cndl.get("three_up") else -1 if cndl.get("three_down") else 0)
    v("Estrategia barrido liquidez",
      1 if st.get("sweep_lo") else -1 if st.get("sweep_hi") else 0)

    # 21-25: estructura, contexto y momentum
    v("Estrategia falsa ruptura",
      -1 if fast.get("false_break_up") or fast.get("recent_false_up") else
      1 if fast.get("false_break_down") or fast.get("recent_false_down") else 0)
    v("Estrategia Ichimoku tendencia",
      1 if r.close > r.span_a and r.close > r.span_b and r.tenkan > r.kijun else
      -1 if r.close < r.span_a and r.close < r.span_b and r.tenkan < r.kijun else 0)
    v("Estrategia Fibonacci retroceso",
      advanced.get("fib_score", 0))
    v("Estrategia VWAP recuperacion",
      1 if pd.notna(r.vwap_proxy) and p.close < p.vwap_proxy and r.close > r.vwap_proxy else
      -1 if pd.notna(r.vwap_proxy) and p.close > p.vwap_proxy and r.close < r.vwap_proxy else 0)
    v("Estrategia ROC aceleracion",
      1 if r.roc5 > 0 and r.roc5 > p.roc5 and r.close > r.open else
      -1 if r.roc5 < 0 and r.roc5 < p.roc5 and r.close < r.open else 0)
    return out

FAMILY_MAP = {
    "tendencia": ["EMA 9/20","EMA 20/50","EMA 50/200","SMA 20/50","SMA 50/200","MACD cruce","MACD histograma","ADX + DI","Ichimoku nube","Heikin Ashi"],
    "impulso": ["RSI 7","RSI 9","RSI 14","RSI 21","Estoc\u00e1stico","CCI","Williams %R","ROC 5/10","Momentum 10"],
    "ruptura": ["Donchian breakout","Bollinger breakout","Keltner breakout","BB squeeze","ATR expansi\u00f3n","Regresi\u00f3n pendiente","Eficiencia direccional"],
    "reversion": ["Bollinger reentrada","RSI extremo","Z-score","Stoch extremo","CCI extremo","Williams extremo"],
    "price_action": ["Envolvente","Pin bar","Marubozu","Tres velas"],
    "estructura": ["Rechazo de nivel","BOS estructura","FVG","Oferta/demanda","Premium/discount"],
    "flujo": ["Volumen/OBV","VWAP proveedor","Cruce EMA pullback","Divergencia RSI simple"],
    "perfil": ["Perfil POC","Zona de valor"],
    "presion_velas": ["Presi\u00f3n de vela proxy"],
    "estructura_avanzada": ["Estructura HH-HL/LH-LL","Retroceso Fibonacci","Ruptura y retesteo"],
    "volatilidad": ["Expansi\u00f3n de volatilidad"],
    "sesion": ["Impulso de sesi\u00f3n"],
    "actividad_corto_plazo": ["Velocidad 1-3-5 velas", "Racha impulsiva corta", "Expansi\u00f3n intrabar"],
    "trampas_falsas": ["Falsa ruptura alcista", "Falsa ruptura bajista", "Ruptura sin seguimiento alcista", "Ruptura sin seguimiento bajista", "Trampa de mecha superior", "Trampa de mecha inferior"],
    "confirmacion_ruptura": ["Ruptura confirmada alcista", "Ruptura confirmada bajista"],
    "configuracion_adaptativa": ["EMA adaptativa r\u00e1pida/lenta", "RSI adaptativo", "RSI adaptativo extremo", "MACD adaptativo", "ADX/DI adaptativo", "Bandas adaptativas", "Canal adaptativo", "ATR adaptativo"],
    "estrategias_tendencia": ["Estrategia EMA 9/21 pullback", "Estrategia triple EMA", "Estrategia SuperTrend proxy", "Estrategia MACD con EMA", "Estrategia ADX continuacion"],
    "estrategias_ruptura": ["Estrategia RSI pullback tendencia", "Estrategia squeeze breakout", "Estrategia Donchian ruptura", "Estrategia Keltner ruptura", "Estrategia expansion ATR"],
    "estrategias_reversion": ["Estrategia Bollinger RSI", "Estrategia Estocastico giro", "Estrategia CCI extremo", "Estrategia Williams giro", "Estrategia ZScore retorno"],
    "estrategias_price_action": ["Estrategia engulfing en zona", "Estrategia pinbar en zona", "Estrategia inside bar ruptura", "Estrategia reversal tres velas", "Estrategia barrido liquidez"],
    "estrategias_contexto": ["Estrategia falsa ruptura", "Estrategia Ichimoku tendencia", "Estrategia Fibonacci retroceso", "Estrategia VWAP recuperacion", "Estrategia ROC aceleracion"],
}

def family_scores(blocks):
    """Promedia por familia; recorta extremos para reducir votos redundantes."""
    result = {}
    for family, names in FAMILY_MAP.items():
        values = np.asarray([safe_float(blocks.get(k, 0.0)) for k in names], dtype=float)
        if len(values) >= 5:
            values = np.sort(values)[1:-1]
        result[family] = float(np.mean(values)) if len(values) else 0.0
    return result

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
    return "TRANSICI\u00d3N"

def compare_call_put(families, weights, anchor_score=0.0, anchor_weight=0.0, chart_bias=0.0, chart_weight=0.0):
    """Calcula CALL y PUT de forma sim\u00e9trica; no invierte una se\u00f1al por movimiento aislado."""
    family_total = sum(weights.get(k, 0.0) for k in families) or 1.0
    normalized = {k: weights.get(k, 0.0) / family_total for k in families}
    base = sum(families[k] * normalized[k] for k in families)
    denominator = 0.78 + max(anchor_weight, 0.0) + max(chart_weight, 0.0)
    signed = (base * 0.78 + anchor_score * max(anchor_weight, 0.0) + chart_bias * max(chart_weight, 0.0)) / denominator
    call_score = float(np.clip((signed + 1.0) * 50.0, 0, 100))
    put_score = float(np.clip((1.0 - signed) * 50.0, 0, 100))
    gap = abs(call_score - put_score)
    direction = "CALL" if call_score >= put_score else "PUT"
    return {"call_score": call_score, "put_score": put_score, "gap": gap,
            "direction": direction, "signed_balance": signed}


def validate_quotex_entry(df, quotex_price, live_price, symbol, tf):
    """Valida discrepancia entre feeds y distancia del precio manual a la \u00faltima vela cerrada."""
    r = df.iloc[-1]
    result = {"valid": quotex_price is None, "fresh": True, "feed_match": None,
              "pips_to_live": None, "atr_distance": None, "warning": None}
    if quotex_price is None:
        result["warning"] = "No se introdujo precio Quotex; no se valid\u00f3 la ubicaci\u00f3n exacta de entrada."
        return result
    q = float(quotex_price)
    if live_price is not None:
        diff_pips = abs(q - float(live_price)) / pip_size(symbol)
        result["pips_to_live"] = diff_pips
        result["feed_match"] = diff_pips <= MAX_QUOTEX_DIFF_PIPS
    else:
        result["warning"] = "No se pudo comparar con el precio puntual de Twelve Data; solo se revisar\u00e1 distancia a la \u00faltima vela."
    atrv = max(safe_float(r.atr), pip_size(symbol))
    distance = abs(q - float(r.close)) / atrv
    result["atr_distance"] = distance
    # La vela usada es la \u00faltima vela cerrada. Distancia > 0.65 ATR indica precio desplazado.
    result["fresh"] = distance <= 0.65
    result["valid"] = bool(result["fresh"] and (result["feed_match"] is not False))
    issues = []
    if result["feed_match"] is False:
        issues.append(f"Quotex y Twelve Data difieren {result['pips_to_live']:.1f} pips")
    if not result["fresh"]:
        issues.append(f"el precio manual est\u00e1 a {distance:.2f} ATR de la \u00faltima vela cerrada")
    result["warning"] = "; ".join(issues) if issues else "Precio manual dentro de los l\u00edmites de validaci\u00f3n."
    return result


def analyze_market(frames, tf, symbol, quotex_price=None, live_price=None, chart_context=None):
    configuration = select_indicator_configuration(frames[tf], symbol, tf)
    d = indicators(frames[tf], configuration)
    r = d.iloc[-1]
    must = [r.close,r.ema20,r.ema50,r.rsi14,r.atr,r.macd_hist,r.adx,r.stochk,r.bbup,r.donhi]
    if any(pd.isna(x) for x in must):
        raise RuntimeError("Indicadores incompletos; no se fabricar\u00e1 una se\u00f1al.")
    cndl, st = candle_data(d), structure_data(d)
    advanced = advanced_market_context(d)
    fast = short_term_activity_context(d)
    blocks = build_strategy_blocks(d,cndl,st,advanced,configuration)
    extra_strategy_blocks = build_extra_strategy_blocks(d, cndl, st, advanced, fast)
    blocks.update(extra_strategy_blocks)
    families = family_scores(blocks)
    families["temporalidades"] = mtf_score(frames)
    regime = configuration["regime"]
    weights = {
        "tendencia":.14,"impulso":.12,"ruptura":.10,"reversion":.08,
        "price_action":.10,"estructura":.12,"flujo":.05,"temporalidades":.10,
        "perfil":.05,"presion_velas":.04,"estructura_avanzada":.07,
        "volatilidad":.05,"sesion":.02,"actividad_corto_plazo":.07,
        "trampas_falsas":.08,"confirmacion_ruptura":.06,"configuracion_adaptativa":.06,
         "estrategias_tendencia":.02,"estrategias_ruptura":.02,
        "estrategias_reversion":.02,"estrategias_price_action":.02,
        "estrategias_contexto":.02,
    }
    if regime.startswith("TENDENCIA"):
        weights["tendencia"] += .025; weights["ruptura"] += .015; weights["confirmacion_ruptura"] += .025; weights["reversion"] -= .035; weights["estrategias_tendencia"] += .01; weights["estrategias_ruptura"] += .01; weights["estrategias_reversion"] -= .01
    elif regime in ("RANGO","LATERAL"):
        weights["reversion"] += .04; weights["trampas_falsas"] += .025; weights["tendencia"] -= .025; weights["ruptura"] -= .02; weights["confirmacion_ruptura"] -= .02; weights["estrategias_reversion"] += .01; weights["estrategias_tendencia"] -= .005; weights["estrategias_ruptura"] -= .005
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
            quote["warning"] = "Cotizaciones dentro del margen configurado; precio Quotex incorporado al rean\u00e1lisis."
        else:
            quote["anchor_weight"] = .05
            quote["warning"] = f"Diferencia alta ({pips:.1f} pips); el precio Quotex influye con peso reducido porque las fuentes no coinciden bien."
    elif quotex_price is None:
        quote["warning"] = "No se proporcion\u00f3 precio de Quotex; an\u00e1lisis basado en Twelve Data."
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
    chart_note = "No se recibi\u00f3 captura del gr\u00e1fico."
    if chart_context:
        seen_symbol = str(chart_context.get("symbol_seen") or "").upper().replace(" ", "").replace("-", "/")
        expected_symbol = symbol.upper().replace(" ", "")
        seen_tf = str(chart_context.get("timeframe_seen") or "").upper().replace(" ", "")
        symbol_match = bool(seen_symbol) and seen_symbol.replace("/", "").replace("-", "") == expected_symbol.replace("/", "")
        tf_match = bool(seen_tf) and seen_tf == tf
        quality = safe_float(chart_context.get("chart_quality"), 0)
        screenshot_price = safe_float(chart_context.get("visible_price"), 0) or None
        reference_price = quotex_price if quotex_price is not None else live_price
        if screenshot_price is not None and reference_price is not None:
            screenshot_price_diff_pips = abs(screenshot_price-float(reference_price))/pip_size(symbol)
            if screenshot_price_diff_pips > 3.0:
                quality = 0.0
                chart_note = f"Precio le\u00eddo en captura difiere de la referencia por {screenshot_price_diff_pips:.1f} pips; se descarta sesgo visual."
        if symbol_match and tf_match and quality >= .50:
            chart_bias = .55*safe_float(chart_context.get("trend_bias"),0) + .45*safe_float(chart_context.get("candle_bias"),0)
            chart_bias = float(np.clip(chart_bias,-1,1)); chart_used = True
            chart_note = str(chart_context.get("notes") or "Captura utilizada como confirmaci\u00f3n visual secundaria.")[:220]
        elif not chart_note.startswith("Precio le\u00eddo"):
            chart_note = "Captura no incorporada: par/temporalidad no coinciden o calidad visual insuficiente."

    entry_validation = validate_quotex_entry(d, quotex_price, live_price, symbol, tf)
    comparison = compare_call_put(families, weights, anchor,
                                  quote.get("anchor_weight", 0.0) if quote["anchor_used"] else 0.0,
                                  chart_bias, .08 if chart_used else 0.0)
    final_signed = comparison["signed_balance"]
    direction = comparison["direction"]
    side = 1 if direction == "CALL" else -1

    directional_families = [v*side for v in families.values()]
    agreeing = sum(1 for v in directional_families if v >= .12)
    disagreeing = sum(1 for v in directional_families if v <= -.12)
    active = [v for v in blocks.values() if v != 0]
    block_agree = sum(1 for v in active if v*side > 0)
    block_disagree = sum(1 for v in active if v*side < 0)
    family_consensus = agreeing/max(len(families),1)
    weighted_consensus = sum(weights.get(k, 0.0) for k, v in families.items() if v*side >= .12)
    weighted_conflict = sum(weights.get(k, 0.0) for k, v in families.items() if v*side <= -.12)
    support = [k for k,v in families.items() if v*side > .12]
    against = [k for k,v in families.items() if v*side < -.12]
    # Puntuacion heuristica ponderada por familias; no es probabilidad estadistica.
    technical_strength = 50 + 45*(.60*abs(final_signed)+.40*weighted_consensus)
    technical_strength -= min(6.0, weighted_conflict*8.0)
    if len(against) >= 4:
        technical_strength -= min(8, len(against) * 1.25)
    if quotex_price is not None and not entry_validation["valid"]:
        technical_strength -= 5
    technical_strength = float(np.clip(technical_strength,50,95))
    if technical_strength >= 78 and len(support) >= 7:
        quality = "CONFLUENCIA T\u00c9CNICA ALTA"
    elif technical_strength >= 67:
        quality = "CONFLUENCIA T\u00c9CNICA MODERADA"
    else:
        quality = "CONFLUENCIA T\u00c9CNICA BAJA \u2014 direcci\u00f3n elegida por balance comparativo"

    # La direcci\u00f3n siempre se entrega; la confirmaci\u00f3n de entrada se eval\u00faa aparte.
    # Si el usuario proporcion\u00f3 precio Quotex, ese precio debe pasar la validaci\u00f3n.
    entry_reasons = []
    entry_confirmed = True
    if technical_strength < 74:
        entry_confirmed = False
        entry_reasons.append("confianza estimada inferior al umbral interno")
    if len(support) < 6:
        entry_confirmed = False
        entry_reasons.append("pocas familias independientes apoyan la direcci\u00f3n")
    if disagreeing > 3:
        entry_confirmed = False
        entry_reasons.append("demasiadas familias contradicen la direcci\u00f3n")
    if comparison["gap"] < 14:
        entry_confirmed = False
        entry_reasons.append("CALL y PUT est\u00e1n demasiado parejos")
    if quotex_price is not None and not entry_validation["valid"]:
        entry_confirmed = False
        entry_reasons.append("el precio de Quotex no pas\u00f3 la validaci\u00f3n")
    if not entry_reasons:
        entry_reasons.append("coincidencia suficiente seg\u00fan los filtros internos")
    return {
        "direction":direction,"confidence":technical_strength,"quality":quality,
        "entry_confirmed":entry_confirmed,"entry_reasons":entry_reasons,
        "regime":regime,"families":families,"weights":weights,"blocks":blocks,
        "support":support,"against":against,"active_blocks":len(active),
        "block_agree":block_agree,"block_disagree":block_disagree,"weighted_consensus":weighted_consensus,"weighted_conflict":weighted_conflict,
        "price":float(r.close),"analysis_price":float(quotex_price if quotex_price is not None else (live_price if live_price is not None else r.close)),
        "quote":quote,"entry_validation":entry_validation,"comparison":comparison,
        "anchor_score":anchor,"chart_bias":chart_bias,"chart_used":chart_used,
        "chart_note":chart_note,"screenshot_price":screenshot_price,
        "screenshot_price_diff_pips":screenshot_price_diff_pips,
        "advanced":advanced,"structure":st,"fast_activity":fast,"configuration":configuration,
        "adaptive_readings": {"ema_fast":float(r.adaptive_ema_fast),"ema_slow":float(r.adaptive_ema_slow),
          "rsi":float(r.adaptive_rsi),"macd_hist":float(r.adaptive_macd_hist),"adx":float(r.adaptive_adx),
          "pdi":float(r.adaptive_pdi),"mdi":float(r.adaptive_mdi),"bb_upper":float(r.adaptive_bb_up),
          "bb_lower":float(r.adaptive_bb_low),"donchian_high":float(r.adaptive_don_hi),"donchian_low":float(r.adaptive_don_low),
          "atr":float(r.adaptive_atr)},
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
        [InlineKeyboardButton("M10",callback_data="TF:M10")],
        [InlineKeyboardButton("Cancelar",callback_data="CANCEL")]
    ])

async def start(update:Update,context:ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("\U0001f916 BOT DE AN\u00c1LISIS FOREX\n\nUsa /analizar para comenzar.\n/cancelar para detener el proceso.")

async def analizar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    try:
        await update.message.reply_text("\U0001f50e Consultando los pares Forex disponibles...")
        pairs = await get_forex_pairs()
        USER_STATE[uid] = {"step":"pair"}
        await update.message.reply_text("Selecciona el par:",reply_markup=pairs_keyboard(pairs))
    except Exception as exc:
        logger.exception("Error cargando pares")
        await update.message.reply_text(f"\u26a0\ufe0f No pude cargar los pares.\n{str(exc)[:250]}")

async def cancelar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    USER_STATE.pop(update.effective_user.id,None)
    await update.message.reply_text("Proceso cancelado. Usa /analizar para comenzar.")

def build_signal_message(symbol, tf, result):
    direction = result["direction"]
    is_call = direction == "CALL"
    color = "\U0001f7e2" if is_call else "\U0001f534"
    entry = result.get("entry_confirmed", False)
    entry_label = "\u2705 ENTRADA CONFIRMADA POR LOS FILTROS" if entry else "\u26a0\ufe0f DIRECCI\u00d3N DETECTADA; ENTRADA NO CONFIRMADA"
    config = result["configuration"]
    family_labels = {"tendencia":"Tendencia", "impulso":"Impulso", "ruptura":"Rupturas",
                     "reversion":"Reversiones", "price_action":"Velas y precio",
                     "estructura":"Estructura", "flujo":"Flujo", "temporalidades":"Temporalidades",
                     "perfil":"Perfil", "presion_velas":"Presion de velas",
                     "estructura_avanzada":"Estructura avanzada", "volatilidad":"Volatilidad",
                     "sesion":"Sesion", "actividad_corto_plazo":"Actividad rapida",
                     "trampas_falsas":"Trampas", "confirmacion_ruptura":"Ruptura confirmada",
                     "configuracion_adaptativa":"Indicadores adaptados",
                     "estrategias_tendencia":"Estrategias de tendencia",
                     "estrategias_ruptura":"Estrategias de ruptura",
                     "estrategias_reversion":"Estrategias de reversion",
                     "estrategias_price_action":"Estrategias de velas",
                     "estrategias_contexto":"Estrategias de contexto"}
    support = [family_labels.get(x, x.replace("_", " ").title()) for x in result["support"][:3]]
    against = [family_labels.get(x, x.replace("_", " ").title()) for x in result["against"][:2]]
    confidence_label = "Confianza estimada del an\u00e1lisis"
    lines = [
        "\U0001f4e3 SE\u00d1AL FOREX",
        f"\U0001f30d {symbol}  |  \u23f1 {tf}",
        "",
        f"{color} {direction} \u2014 {'SUBE' if is_call else 'BAJA'}",
        entry_label,
        "",
        f"\U0001f3af {confidence_label}: {result['confidence']:.0f}/100",
        f"\U0001f4c8 Mercado: {config['regime']} | Volatilidad: {config['volatility_state']}",
        f"\U0001f552 Pr\u00f3xima vela: {next_candle_time(tf).strftime('%H:%M UTC')}",
        f"\u231b Horizonte orientativo: {TIMEFRAMES[tf]['minutes']} minuto(s)",
        "",
        "\U0001f4ca RESUMEN",
        "A favor: " + (", ".join(support) if support else "confirmaciones limitadas"),
        "En contra: " + (", ".join(against) if against else "sin contradicciones dominantes"),
        "",
        f"\u2699\ufe0f Indicadores seleccionados: EMA {config['ema_fast']}/{config['ema_slow']} \u00b7 RSI {config['rsi_period']} \u00b7 MACD {config['macd_fast']}/{config['macd_slow']}/{config['macd_signal']} \u00b7 ADX {config['adx_period']}",
    ]
    q = result["quote"]
    if q.get("quotex") is not None:
        lines.append(f"\U0001f4b1 Precio Quotex: {api_price_format(symbol, q['quotex'])}")
    elif q.get("twelve") is not None:
        lines.append(f"\U0001f4b1 Precio de referencia: {api_price_format(symbol, q['twelve'])}")
    if q.get("warning") and q.get("quotex") is not None:
        lines.append("\u26a0\ufe0f " + q["warning"])
    if not entry:
        lines.append("Motivo: " + "; ".join(result.get("entry_reasons", [])[:2]) + ".")
    lines += [
        "",
        "La confianza es una puntuaci\u00f3n orientativa de confluencia, NO un porcentaje estad\u00edstico de acierto. Se calibrar\u00e1 con resultados hist\u00f3ricos."
    ]
    return "\n".join(lines)


def build_configuration_message(symbol, tf, result):
    c = result["configuration"]
    a = result["adaptive_readings"]
    return "\n".join([
        "\u2699\ufe0f CONFIGURACI\u00d3N DIN\u00c1MICA DE INDICADORES",
        f"Par: {symbol} | Temporalidad: {tf}",
        f"Perfil: {c['regime']} | Volatilidad: {c['volatility_state']} ({c['atr_ratio']:.2f}x)",
        f"EMA r\u00e1pida/lenta: {c['ema_fast']}/{c['ema_slow']} | lecturas: {a['ema_fast']:.6f}/{a['ema_slow']:.6f}",
        f"RSI: per\u00edodo {c['rsi_period']} | lectura {a['rsi']:.1f} | sobreventa {c['rsi_oversold']} / sobrecompra {c['rsi_overbought']}",
        f"MACD: {c['macd_fast']}/{c['macd_slow']}/{c['macd_signal']} | histograma {a['macd_hist']:+.6f}",
        f"Bandas Bollinger: {c['bb_period']} per\u00edodos, {c['bb_deviations']:.1f} desviaciones | superior {a['bb_upper']:.6f}, inferior {a['bb_lower']:.6f}",
        f"ATR: per\u00edodo {c['atr_period']} | lectura {a['atr']:.6f}",
        f"ADX/DI: per\u00edodo {c['adx_period']} | ADX {a['adx']:.1f}, +DI {a['pdi']:.1f}, -DI {a['mdi']:.1f}",
        f"Donchian: {c['donchian_period']} per\u00edodos | techo {a['donchian_high']:.6f}, suelo {a['donchian_low']:.6f}",
        "Indicadores fijos complementarios: EMA 5/9/12/20/21/26/50/100/200; SMA 20/50/100/200; RSI 7/9/14/21; MACD 12/26/9; Bollinger 20 y 2 desviaciones; ATR 14; ADX/DI 14; Estoc\u00e1stico 14/3; CCI 20; Williams %R 14; ROC 5/10; Momentum 10; Donchian 20; Keltner EMA20 \u00b1 2 ATR; Z-score 30; regresi\u00f3n 20; Ichimoku 9/26/52; VWAP/OBV solo si el proveedor entrega volumen.",
        "Bloques de contexto: patrones de velas, BOS, barridos de liquidez aproximados, m\u00e1ximos/m\u00ednimos iguales, FVG aproximado, oferta/demanda aproximada, premium/discount, Fibonacci, perfil POC proxy, presi\u00f3n de vela proxy, swings HH-HL/LH-LL, ruptura/retest, sesiones, velocidad 1/3/5 velas, expansi\u00f3n, trampas y seguimiento de ruptura.",
        "Motivo de selecci\u00f3n: " + c["selection_reason"],
        "Nota: configuraci\u00f3n adaptativa por reglas transparentes; no es optimizaci\u00f3n entrenada ni garantiza rentabilidad. Los par\u00e1metros se deben validar con backtesting fuera de muestra."
    ])



BLOCK_DESCRIPTIONS = {
    "EMA 9/20":"compara medias r\u00e1pidas para detectar direcci\u00f3n corta.", "EMA 20/50":"mide la tendencia intermedia.",
    "EMA 50/200":"identifica sesgo tendencial amplio.", "SMA 20/50":"contrasta medias simples de corto y medio plazo.",
    "SMA 50/200":"contrasta la estructura de tendencia m\u00e1s amplia.", "MACD cruce":"comprueba cruce entre l\u00ednea MACD y se\u00f1al.",
    "MACD histograma":"mide aceleraci\u00f3n o p\u00e9rdida de impulso MACD.", "ADX + DI":"filtra fuerza de tendencia y direcci\u00f3n +DI/-DI.",
    "Ichimoku nube":"compara precio con la nube de equilibrio Ichimoku.", "Heikin Ashi":"suaviza el sesgo de las velas.",
    "RSI 7":"mide impulso muy corto.", "RSI 9":"mide impulso corto.", "RSI 14":"mide impulso est\u00e1ndar.",
    "RSI 21":"mide impulso m\u00e1s lento.", "Estoc\u00e1stico":"compara cierre con el rango reciente y su se\u00f1al.",
    "CCI":"detecta desviaci\u00f3n del precio respecto a su media.", "Williams %R":"ubica el cierre dentro del rango reciente.",
    "ROC 5/10":"compara cambio porcentual a 5 y 10 velas.", "Momentum 10":"mide desplazamiento neto de 10 velas.",
    "Donchian breakout":"detecta cierre fuera del canal previo.", "Bollinger breakout":"detecta salida de las bandas Bollinger.",
    "Keltner breakout":"detecta salida del canal Keltner ajustado por ATR.", "BB squeeze":"busca compresi\u00f3n de bandas y posible expansi\u00f3n.",
    "ATR expansi\u00f3n":"compara volatilidad actual con su historial reciente.", "Regresi\u00f3n pendiente":"estima pendiente lineal del precio.",
    "Eficiencia direccional":"distingue desplazamiento direccional de movimiento err\u00e1tico.",
    "Bollinger reentrada":"detecta regreso al interior tras cierre fuera de banda.",
    "RSI extremo":"marca zonas RSI de sobreventa o sobrecompra.", "Z-score":"mide distancia estad\u00edstica del precio respecto a su media.",
    "Stoch extremo":"busca giro del estoc\u00e1stico en zonas extremas.", "CCI extremo":"busca extremos del CCI.",
    "Williams extremo":"busca extremos de Williams %R.", "Envolvente":"detecta patr\u00f3n envolvente alcista o bajista.",
    "Pin bar":"detecta rechazo de precio mediante mecha larga.", "Marubozu":"detecta vela de cuerpo amplio y mechas peque\u00f1as.",
    "Tres velas":"comprueba tres cierres consecutivos en la misma direcci\u00f3n.",
    "Rechazo de nivel":"detecta barrido y recuperaci\u00f3n/rechazo de m\u00e1ximo o m\u00ednimo previo.",
    "BOS estructura":"detecta ruptura de estructura por cierre.", "FVG":"marca desequilibrio aproximado entre velas.",
    "Oferta/demanda":"busca proximidad a extremos recientes con reacci\u00f3n de vela.",
    "Premium/discount":"ubica el precio por encima o debajo del punto medio del rango.",
    "Volumen/OBV":"usa OBV solo si el proveedor entrega volumen utilizable.",
    "VWAP proveedor":"compara precio con VWAP calculado usando volumen informado.",
    "Cruce EMA pullback":"busca retroceso y recuperaci\u00f3n de EMA en direcci\u00f3n de tendencia.",
    "Divergencia RSI simple":"compara direcci\u00f3n reciente del precio y RSI para divergencia b\u00e1sica.",
    "Perfil POC":"compara precio con nodo de mayor concentraci\u00f3n; proxy si no hay volumen real.",
    "Zona de valor":"comprueba si precio sale del \u00e1rea de valor aproximada.",
    "Presi\u00f3n de vela proxy":"estima presi\u00f3n compradora/vendedora con cuerpo y rango de velas.",
    "Estructura HH-HL/LH-LL":"eval\u00faa secuencia de m\u00e1ximos y m\u00ednimos oscilantes.",
    "Retroceso Fibonacci":"ubica precio respecto a zona media y nivel 61.8% del rango reciente.",
    "Ruptura y retesteo":"busca ruptura previa y prueba de su nivel.",
    "Expansi\u00f3n de volatilidad":"compara ATR actual con mediana reciente.",
    "Impulso de sesi\u00f3n":"resume direcci\u00f3n media de velas recientes en sesi\u00f3n UTC aproximada.",
    "Velocidad 1-3-5 velas":"compara desplazamiento a 1, 3 y 5 velas normalizado por ATR.",
    "Racha impulsiva corta":"detecta tres cierres consecutivos con desplazamiento suficiente.",
    "Expansi\u00f3n intrabar":"detecta rango de vela expandido y cuerpo direccional.",
    "Falsa ruptura alcista":"busca barrido sobre resistencia con cierre de vuelta debajo.",
    "Falsa ruptura bajista":"busca barrido bajo soporte con cierre de vuelta encima.",
    "Ruptura sin seguimiento alcista":"detecta p\u00e9rdida r\u00e1pida del nivel tras ruptura alcista.",
    "Ruptura sin seguimiento bajista":"detecta recuperaci\u00f3n r\u00e1pida del nivel tras ruptura bajista.",
    "Trampa de mecha superior":"detecta rechazo vendedor por mecha superior dominante.",
    "Trampa de mecha inferior":"detecta rechazo comprador por mecha inferior dominante.",
    "Ruptura confirmada alcista":"exige cierre sobre rango, margen ATR y cuerpo comprador amplio.",
    "Ruptura confirmada bajista":"exige cierre bajo rango, margen ATR y cuerpo vendedor amplio.",
    "EMA adaptativa r\u00e1pida/lenta":"compara EMA seleccionadas para par, temporalidad y r\u00e9gimen.",
    "RSI adaptativo":"mide impulso usando el per\u00edodo elegido din\u00e1micamente.",
    "RSI adaptativo extremo":"aplica umbrales de sobrecompra/sobreventa seg\u00fan r\u00e9gimen.",
    "MACD adaptativo":"mide impulso con per\u00edodos MACD seleccionados din\u00e1micamente.",
    "ADX/DI adaptativo":"mide fuerza y direcci\u00f3n con per\u00edodo ADX adaptado.",
    "Bandas adaptativas":"detecta expansi\u00f3n fuera de Bollinger con per\u00edodo/desviaci\u00f3n adaptados.",
    "Canal adaptativo":"detecta ruptura del canal Donchian con ventana adaptada.",
    "ATR adaptativo":"mide rango verdadero con per\u00edodo adaptado a temporalidad/volatilidad."
}

for _strategy_name in [
    "Estrategia EMA 9/21 pullback", "Estrategia triple EMA", "Estrategia SuperTrend proxy",
    "Estrategia MACD con EMA", "Estrategia ADX continuacion", "Estrategia RSI pullback tendencia",
    "Estrategia squeeze breakout", "Estrategia Donchian ruptura", "Estrategia Keltner ruptura",
    "Estrategia expansion ATR", "Estrategia Bollinger RSI", "Estrategia Estocastico giro",
    "Estrategia CCI extremo", "Estrategia Williams giro", "Estrategia ZScore retorno",
    "Estrategia engulfing en zona", "Estrategia pinbar en zona", "Estrategia inside bar ruptura",
    "Estrategia reversal tres velas", "Estrategia barrido liquidez", "Estrategia falsa ruptura",
    "Estrategia Ichimoku tendencia", "Estrategia Fibonacci retroceso",
    "Estrategia VWAP recuperacion", "Estrategia ROC aceleracion"
]:
    BLOCK_DESCRIPTIONS.setdefault(_strategy_name, "eval\u00faa una regla adicional de tendencia, ruptura, reversi\u00f3n, acci\u00f3n del precio o contexto; requiere validaci\u00f3n hist\u00f3rica.")



def build_block_audit(result):
    side = result["direction"]
    lines = ["\U0001f9fe AUDITOR\u00cdA DE TODOS LOS BLOQUES", f"Direcci\u00f3n comparada: {side} ({'SUBE' if side=='CALL' else 'BAJA'})", "Cada bloque muestra su voto t\u00e9cnico actual; NEUTRO significa que no detect\u00f3 una condici\u00f3n clara."]
    for family, names in FAMILY_MAP.items():
        lines.append(f"\n\u3010{family.upper()}\u3011")
        for name in names:
            value = safe_float(result["blocks"].get(name, 0))
            if value == 0:
                state = "NEUTRO"
            elif value > 0:
                state = "A FAVOR CALL / SUBE" if side == "CALL" else "EN CONTRA DE PUT"
            else:
                state = "A FAVOR PUT / BAJA" if side == "PUT" else "EN CONTRA DE CALL"
            description = BLOCK_DESCRIPTIONS.get(name, "eval\u00faa una condici\u00f3n t\u00e9cnica del mercado.")
            lines.append(f"\u2022 {name}: {description} Resultado: {state}.")
    return "\n".join(lines)


def split_telegram_text(text, limit=3800):
    chunks, current = [], ""
    for line in text.splitlines():
        candidate = (current + "\n" + line).strip() if current else line
        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


async def run_analysis_and_send(message,symbol,tf,quotex_price=None,chart_context=None):
    status = await message.reply_text(f"\u23f3 Analizando {symbol} {tf}: bloques t\u00e9cnicos ampliados, precio Quotex y temporalidades...")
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
        # Telegram recibe un resumen claro. La auditor\u00eda extensa ya no se env\u00eda autom\u00e1ticamente.
        await message.reply_text(build_signal_message(symbol,tf,result))
    except Exception as exc:
        logger.exception("Error analizando %s %s",symbol,tf)
        await message.reply_text(f"\u26a0\ufe0f No se pudo completar el an\u00e1lisis; no se inventar\u00e1 una entrada.\n{str(exc)[:250]}")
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
        "Ahora env\u00edame una CAPTURA del gr\u00e1fico de Quotex donde se vea el par y las velas. "
        "La captura ser\u00e1 una confirmaci\u00f3n visual secundaria; Twelve Data seguir\u00e1 aportando los c\u00e1lculos num\u00e9ricos.",
        reply_markup=keyboard)

async def screenshot_handler(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    state = USER_STATE.get(uid)
    if not state or state.get("step") != "quotex_screenshot":
        return
    photo = update.message.photo[-1] if update.message.photo else None
    document = update.message.document if update.message.document else None
    if not photo and not document:
        await update.message.reply_text("Env\u00edame la captura como imagen JPG, PNG o WEBP, o pulsa Continuar sin captura.")
        return
    if document and (document.mime_type not in ("image/jpeg", "image/png", "image/webp") or document.file_size and document.file_size > 12_000_000):
        await update.message.reply_text("El archivo debe ser JPG, PNG o WEBP y pesar menos de 12 MB.")
        return
    lock = get_user_lock(uid)
    if lock.locked():
        await update.message.reply_text("Ya tienes un an\u00e1lisis en curso.")
        return
    async with lock:
        status = await update.message.reply_text("\U0001f5bc\ufe0f Revisando la captura y combin\u00e1ndola con los datos num\u00e9ricos...")
        chart_context = None
        try:
            media = photo if photo else document
            telegram_file = await context.bot.get_file(media.file_id)
            image_bytes = bytes(await telegram_file.download_as_bytearray())
            mime_type = "image/jpeg" if photo else document.mime_type
            chart_context = await analyze_chart_screenshot(image_bytes,mime_type,state["symbol"],state["timeframe"])
        except Exception as exc:
            logger.warning("No se pudo analizar la captura: %s",exc)
            await update.message.reply_text(f"\u26a0\ufe0f No pude incorporar la captura: {str(exc)[:180]}\nContinuar\u00e9 con el precio que escribiste y las velas de Twelve Data.")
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
            await query.edit_message_text("Selecci\u00f3n vencida o no v\u00e1lida. Usa /analizar.")
            return
        USER_STATE[uid] = {"step":"timeframe","symbol":symbol}
        await query.edit_message_text(f"Par seleccionado: {symbol}\n\nElige la temporalidad:",reply_markup=timeframe_keyboard())
        return
    if query.data == "IMG:SKIP":
        state = USER_STATE.get(uid)
        if not state or state.get("step") != "quotex_screenshot":
            await query.edit_message_text("La selecci\u00f3n expir\u00f3. Usa /analizar.")
            return
        USER_STATE.pop(uid,None)
        lock = get_user_lock(uid)
        if lock.locked():
            await query.edit_message_text("Ya tienes un an\u00e1lisis en curso.")
            return
        async with lock:
            await query.edit_message_text("\u23f3 Analizando precio Quotex y velas de Twelve Data sin captura...")
            await run_analysis_and_send(query.message,state["symbol"],state["timeframe"],state.get("quotex_price"),None)
        return
    if query.data.startswith("TF:"):
        tf = query.data.split(":",1)[1]
        state = USER_STATE.get(uid)
        if not state or state.get("step")!="timeframe":
            await query.edit_message_text("La selecci\u00f3n expir\u00f3. Usa /analizar.")
            return
        if tf not in ("M1","M5","M10"):
            await query.edit_message_text("Temporalidad no v\u00e1lida. Usa M1, M5 o M10.")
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
            await query.edit_message_text("La selecci\u00f3n expir\u00f3. Usa /analizar.")
            return
        USER_STATE.pop(uid,None)
        lock = get_user_lock(uid)
        if lock.locked():
            await query.edit_message_text("Ya tienes un an\u00e1lisis en curso.")
            return
        async with lock:
            await query.edit_message_text("\u23f3 Analizando sin comparaci\u00f3n manual de Quotex...")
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
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, screenshot_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND,quote_price_handler))
    app.add_error_handler(error_handler)
    logger.info("Bot Forex iniciado. Temporalidades habilitadas: M1, M5, M10; M15 es contexto interno.")
    try:
        app.run_polling(drop_pending_updates=True)
    finally:
        server.shutdown()
        server.server_close()

if __name__ == "__main__":
    main()

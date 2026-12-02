# -*- coding: utf-8 -*-
import asyncio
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
MIN_ENTRY_CONFIDENCE = float(os.getenv("MIN_ENTRY_CONFIDENCE", "85"))
MAX_QUOTEX_DIFF_PIPS = float(os.getenv("QUOTEX_MAX_PRICE_DIFF_PIPS", "2.0"))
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


# ============================== 45 STRATEGY BLOCKS ==============================
# Cada bloque devuelve -1 (bajista), 0 (neutral) o +1 (alcista).
# Se agrupan por familias para no contar varias veces la misma informaciÃ³n correlacionada.
def build_strategy_blocks(d, cndl, st):
    r, p = d.iloc[-1], d.iloc[-2]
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
    return s

FAMILY_MAP = {
    "tendencia": ["EMA 9/20","EMA 20/50","EMA 50/200","SMA 20/50","SMA 50/200","MACD cruce","MACD histograma","ADX + DI","Ichimoku nube","Heikin Ashi"],
    "impulso": ["RSI 7","RSI 9","RSI 14","RSI 21","EstocÃ¡stico","CCI","Williams %R","ROC 5/10","Momentum 10"],
    "ruptura": ["Donchian breakout","Bollinger breakout","Keltner breakout","BB squeeze","ATR expansiÃ³n","RegresiÃ³n pendiente","Eficiencia direccional"],
    "reversion": ["Bollinger reentrada","RSI extremo","Z-score","Stoch extremo","CCI extremo","Williams extremo"],
    "price_action": ["Envolvente","Pin bar","Marubozu","Tres velas"],
    "estructura": ["Rechazo de nivel","BOS estructura","FVG","Oferta/demanda","Premium/discount"],
    "flujo": ["Volumen/OBV","VWAP proveedor","Cruce EMA pullback","Divergencia RSI simple"],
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

def analyze_market(frames, tf, symbol, quotex_price=None, live_price=None):
    d = indicators(frames[tf])
    r = d.iloc[-1]
    must = [r.close,r.ema20,r.ema50,r.rsi14,r.atr,r.macd_hist,r.adx,r.stochk,r.bbup,r.donhi]
    if any(pd.isna(x) for x in must):
        raise RuntimeError("Indicadores incompletos; no se fabricarÃ¡ una seÃ±al.")
    cndl, st = candle_data(d), structure_data(d)
    blocks = build_strategy_blocks(d,cndl,st)
    families = family_scores(blocks)
    families["temporalidades"] = mtf_score(frames)
    regime = market_regime(r)
    weights = {"tendencia":.20,"impulso":.16,"ruptura":.12,"reversion":.10,
               "price_action":.13,"estructura":.15,"flujo":.06,"temporalidades":.08}
    if regime.startswith("TENDENCIA"):
        weights["tendencia"] += .05
        weights["ruptura"] += .03
        weights["reversion"] -= .04
    elif regime in ("RANGO","LATERAL"):
        weights["reversion"] += .06
        weights["tendencia"] -= .03
        weights["ruptura"] -= .03
    total_w = sum(weights.values())
    weights = {k:v/total_w for k,v in weights.items()}
    signed = sum(families[k]*weights[k] for k in weights)
    direction = "CALL" if signed >= 0 else "PUT"
    side = 1 if direction=="CALL" else -1
    family_values = [v*side for v in families.values()]
    agreeing = sum(1 for v in family_values if v >= .15)
    disagreeing = sum(1 for v in family_values if v <= -.15)
    active = [v for v in blocks.values() if v != 0]
    block_agree = sum(1 for v in active if v*side > 0)
    block_disagree = sum(1 for v in active if v*side < 0)
    # Confianza tÃ©cnica: consenso entre familias y bloques activos, no probabilidad de ganar.
    family_consensus = agreeing / max(len(families),1)
    active_consensus = block_agree / max(block_agree+block_disagree,1)
    balance = abs(signed)
    confidence = 50 + 25*family_consensus + 15*active_consensus + 10*min(balance,1)
    confidence = max(50.0,min(99.0,confidence))
    # CotizaciÃ³n de Quotex se compara con el precio puntual de Twelve Data.
    quote = {"available":False,"quotex":quotex_price,"twelve":live_price,"pips":None,"warning":None}
    if quotex_price is not None and live_price is not None:
        diff = abs(float(quotex_price)-float(live_price))
        pips = diff/pip_size(symbol)
        quote.update({"available":True,"pips":pips})
        if pips > MAX_QUOTEX_DIFF_PIPS:
            quote["warning"] = f"Diferencia alta: {pips:.1f} pips. No entrar hasta verificar."
            confidence = min(confidence, 70.0)
    elif quotex_price is None:
        quote["warning"] = "No se comparÃ³ el precio de Quotex."
    else:
        quote["warning"] = "No se pudo obtener el precio actual de Twelve Data."
    # Cotizaciones muy alejadas bloquean confirmaciÃ³n, nunca se maquillan.
    data_ok = len(d) >= MIN_CANDLES and r.close > 0
    confirmed = confidence >= MIN_ENTRY_CONFIDENCE and disagreeing <= 1 and data_ok and quote["available"]
    if quote["available"] and quote["pips"] > MAX_QUOTEX_DIFF_PIPS:
        confirmed = False
    if agreeing < 4:
        confirmed = False
    support = [k for k,v in families.items() if v*side > .12]
    against = [k for k,v in families.items() if v*side < -.12]
    return {
        "direction":direction,"confidence":confidence,"confirmed":confirmed,
        "regime":regime,"families":families,"blocks":blocks,"support":support,
        "against":against,"active_blocks":len(active),"block_agree":block_agree,
        "block_disagree":block_disagree,"price":float(r.close),"quote":quote,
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
    status = "â ENTRY CONFIRMED â" if result["confirmed"] else "â³ SEÃAL NO CONFIRMADA â³"
    time_text = next_candle_time(tf).strftime("%H:%M UTC")
    expiry = TIMEFRAMES[tf]["minutes"]
    q = result["quote"]
    lines = [
        status,
        "",
        f"ð Par: {symbol}",
        f"â ExpiraciÃ³n: {tf}",
        f"ð DirecciÃ³n: {color} {direction}",
        f"â° Hora de entrada: {time_text}",
        "",
        f"ð¯ Confianza tÃ©cnica: {result['confidence']:.0f}%",
        f"ð§  Bloques revisados: {len(result['blocks'])} estrategias",
        f"ð¤ Bloques activos a favor: {result['block_agree']}",
        f"âï¸ Familias a favor: {len(result['support'])}/8",
    ]
    if not result["confirmed"]:
        lines += ["",f"â ï¸ No se confirma entrada: se exige al menos {MIN_ENTRY_CONFIDENCE:.0f}% y confluencia suficiente."]
    if q["available"]:
        lines += ["",f"ð± Precio Quotex: {api_price_format(symbol,q['quotex'])}",
                  f"ð± Precio Twelve Data: {api_price_format(symbol,q['twelve'])}",
                  f"ð Diferencia: {q['pips']:.1f} pips"]
    if q.get("warning"):
        lines += [f"â ï¸ {q['warning']}"]
    lines += ["",f"ð Contexto: {result['regime']}"]
    if result["support"]:
        lines += ["ð A favor: "+", ".join(result["support"][:4])]
    if result["against"]:
        lines += ["ð En contra: "+", ".join(result["against"][:3])]
    lines += ["","La confianza es una puntuaciÃ³n de consenso tÃ©cnico, no una probabilidad ni garantÃ­a de ganancia."]
    return "\n".join(lines)

async def run_analysis_and_send(message,symbol,tf,quotex_price=None):
    status = await message.reply_text(f"â³ Analizando {symbol} {tf}: 45 bloques y contexto de temporalidades...")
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
        result = analyze_market(frames_result,tf,symbol,quotex_price,live_price)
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
    symbol,tf = state["symbol"],state["timeframe"]
    USER_STATE.pop(uid,None)
    lock = get_user_lock(uid)
    if lock.locked():
        await update.message.reply_text("Ya tienes un anÃ¡lisis en curso.")
        return
    async with lock:
        await run_analysis_and_send(update.message,symbol,tf,price)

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
            "Ejemplo: 1.08395\n\nSi no lo tienes, pulsa Continuar sin comparar.",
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

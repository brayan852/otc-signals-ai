
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from curl_cffi.requests import Response as CurlResponse

# Compatibilidad para librerías que esperan reason_phrase.
if not hasattr(CurlResponse, "reason_phrase"):
    CurlResponse.reason_phrase = property(
        lambda self: getattr(self, "reason", "")
    )

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)
from pyquotex.stable_api import Quotex


# =============== CONFIGURACIÓN ===============

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
QX_EMAIL = os.environ["QUOTEX_EMAIL"]
QX_PASSWORD = os.environ["QUOTEX_PASSWORD"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]

BASE_URL = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))

TZ = ZoneInfo("America/Santo_Domingo")

TIMEFRAMES = {
    600: "M10",
    300: "M5",
    60: "M1",
}

ANALYSIS_SECONDS = 60
CANDLE_COUNT = 80
CANDLE_TIMEOUT = 6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("quotex_bot")

app = Application.builder().token(TOKEN).updater(None).build()
analysis_lock = asyncio.Lock()


# =============== INDICADORES ===============

def ema_series(values, period):
    if len(values) < period:
        return []

    multiplier = 2 / (period + 1)
    result = sum(values[:period]) / period
    output = [None] * (period - 1)
    output.append(result)

    for value in values[period:]:
        result = value * multiplier + result * (1 - multiplier)
        output.append(result)

    return output


def ema(values, period):
    series = ema_series(values, period)
    return series[-1] if series else None


def rsi(values, period=14):
    if len(values) < period + 1:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    recent = changes[-period:]

    gains = [max(change, 0) for change in recent]
    losses = [abs(min(change, 0)) for change in recent]

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:
        return 100.0

    if avg_gain == 0:
        return 0.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd_values(values):
    fast = ema_series(values, 12)
    slow = ema_series(values, 26)

    if not fast or not slow:
        return None, None

    macd_line = []

    for fast_value, slow_value in zip(fast, slow):
        if fast_value is None or slow_value is None:
            continue

        macd_line.append(fast_value - slow_value)

    signal_line = ema(macd_line, 9)

    if not macd_line or signal_line is None:
        return None, None

    return macd_line[-1], signal_line


def price_action_direction(opens, highs, lows, closes):
    if len(closes) < 3:
        return None

    last_open = opens[-1]
    last_close = closes[-1]
    previous_high = highs[-2]
    previous_low = lows[-2]

    # Ruptura del máximo anterior.
    if last_close > previous_high and last_close > last_open:
        return "CALL"

    # Ruptura del mínimo anterior.
    if last_close < previous_low and last_close < last_open:
        return "PUT"

    return None


def analyze_candles(candles):
    if not isinstance(candles, list) or len(candles) < 60:
        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Datos insuficientes",
        }

    try:
        # Las velas deben venir ordenadas de antiguas a recientes.
        # Se excluye la última porque puede estar abierta.
        closed = candles[:-1]

        opens = [float(c["open"]) for c in closed]
        highs = [float(c["high"]) for c in closed]
        lows = [float(c["low"]) for c in closed]
        closes = [float(c["close"]) for c in closed]

        fast = ema(closes, 9)
        slow = ema(closes, 21)
        momentum = rsi(closes, 14)

        macd_line, signal_line = macd_values(closes)

        if any(
            value is None
            for value in (fast, slow, momentum, macd_line, signal_line)
        ):
            return {
                "direction": None,
                "candidate": None,
                "score": 0,
                "reason": "Indicadores incompletos",
            }

        trend = None
        if fast > slow:
            trend = "CALL"
        elif fast < slow:
            trend = "PUT"

        momentum_direction = None
        if momentum > 50:
            momentum_direction = "CALL"
        elif momentum < 50:
            momentum_direction = "PUT"

        macd_direction = None
        if macd_line > signal_line:
            macd_direction = "CALL"
        elif macd_line < signal_line:
            macd_direction = "PUT"

        price_action = price_action_direction(
            opens,
            highs,
            lows,
            closes,
        )

        votes = {
            "CALL": 0,
            "PUT": 0,
        }

        for direction in (
            trend,
            momentum_direction,
            macd_direction,
            price_action,
        ):
            if direction in votes:
                votes[direction] += 1

        direction = None
        candidate = None

        if votes["CALL"] >= 3:
            direction = "CALL"
        elif votes["PUT"] >= 3:
            direction = "PUT"

        if votes["CALL"] > votes["PUT"]:
            candidate = "CALL"
        elif votes["PUT"] > votes["CALL"]:
            candidate = "PUT"

        return {
            "direction": direction,
            "candidate": candidate,
            "score": max(votes.values()),
            "rsi": round(momentum, 2),
            "ema": trend,
            "macd": macd_direction,
            "price_action": price_action,
            "votes": votes,
            "reason": "Análisis técnico completado",
        }

    except (KeyError, TypeError, ValueError, IndexError) as error:
        log.exception("Error calculando indicadores: %s", error)

        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Error procesando velas",
        }


# =============== CONEXIÓN QUOTEX ===============

async def connect_quotex():
    client = Quotex(
        email=QX_EMAIL,
        password=QX_PASSWORD,
        host="qxbroker.com",
        lang="es",
    )

    # Seleccionar DEMO mediante el método de la biblioteca.
    client.set_account_mode("PRACTICE")

    connected, reason = await client.connect()

    if not connected:
        await client.close()
        raise ConnectionError(
            f"No se pudo conectar con Quotex: {reason}"
        )

    authenticated = await client.check_connect()

    if not authenticated:
        await client.close()
        raise ConnectionError(
            "La conexión WebSocket no quedó autenticada."
        )

    return client


async def get_otc_assets(client):
    assets_data = await client.get_all_assets()

    if not isinstance(assets_data, dict):
        raise RuntimeError(
            "Quotex no devolvió el diccionario de activos."
        )

    assets = [
        name
        for name in assets_data.keys()
        if isinstance(name, str)
        and "_otc" in name.lower()
    ]

    if not assets:
        raise RuntimeError(
            "No se encontraron activos OTC disponibles."
        )

    return assets


# =============== ANÁLISIS DE VELAS ===============

async def get_timeframe_analysis(client, asset, period):
    candles = await asyncio.wait_for(
        client.get_candles(
            asset,
            time.time(),
            period * CANDLE_COUNT,
            period,
            timeout=CANDLE_TIMEOUT,
        ),
        timeout=CANDLE_TIMEOUT + 2,
    )

    if not candles:
        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Quotex no devolvió velas",
        }

    return analyze_candles(candles)


async def analyze_asset(client, asset):
    results = {}

    for period, timeframe in TIMEFRAMES.items():
        try:
            results[period] = await get_timeframe_analysis(
                client,
                asset,
                period,
            )

        except asyncio.TimeoutError:
            log.warning(
                "Tiempo agotado: %s %s",
                asset,
                timeframe,
            )

            results[period] = {
                "direction": None,
                "candidate": None,
                "score": 0,
                "reason": "Tiempo agotado",
            }

        except Exception as error:
            log.exception(
                "Error en %s %s: %s",
                asset,
                timeframe,
                error,
            )

            results[period] = {
                "direction": None,
                "candidate": None,
                "score": 0,
                "reason": str(error),
            }

    strong_calls = sum(
        result.get("direction") == "CALL"
        for result in results.values()
    )

    strong_puts = sum(
        result.get("direction") == "PUT"
        for result in results.values()
    )

    candidate_calls = sum(
        result.get("candidate") == "CALL"
        for result in results.values()
    )

    candidate_puts = sum(
        result.get("candidate") == "PUT"
        for result in results.values()
    )

    final_direction = None
    candidate_direction = None

    if strong_calls >= 2:
        final_direction = "CALL"
    elif strong_puts >= 2:
        final_direction = "PUT"

    if candidate_calls > candidate_puts:
        candidate_direction = "CALL"
    elif candidate_puts > candidate_calls:
        candidate_direction = "PUT"

    total_score = sum(
        result.get("score", 0)
        for result in results.values()
    )

    return {
        "asset": asset,
        "results": results,
        "direction": final_direction,
        "candidate": candidate_direction,
        "confirmations": max(strong_calls, strong_puts),
        "total_score": total_score,
    }


# =============== FORMATO DE RESULTADO ===============

def format_timeframe_result(result):
    direction = result.get("direction")
    candidate = result.get("candidate")

    if direction == "CALL":
        return "🟢 CALL"

    if direction == "PUT":
        return "🔴 PUT"

    if candidate == "CALL":
        return "🟡 Candidato CALL"

    if candidate == "PUT":
        return "🟡 Candidato PUT"

    return "⚪ Sin confirmar"


def format_analysis_result(best):
    now = datetime.now(TZ).strftime("%H:%M:%S")

    asset = best["asset"]
    results = best["results"]

    details = []

    for period, timeframe in TIMEFRAMES.items():
        details.append(
            f"{timeframe}: "
            f"{format_timeframe_result(results[period])}"
        )

    timeframe_text = "\n".join(details)

    if best["direction"]:
        direction = best["direction"]

        if direction == "CALL":
            final_text = "🟢 CALL — SUBE"
        else:
            final_text = "🔴 PUT — BAJA"

        return (
            "✅ ANÁLISIS TERMINADO\n\n"
            f"💹 Par: {asset}\n\n"
            "📊 RESULTADO POR TEMPORALIDAD\n"
            f"{timeframe_text}\n\n"
            "🎯 SEÑAL FINAL\n"
            f"{final_text}\n"
            f"📈 Confirmaciones: {best['confirmations']}/3\n"
            "⏱ Entrada objetivo: próxima vela M10\n"
            f"🕒 Hora: {now} Santo Domingo\n\n"
            "⚠️ Resultado técnico, no garantía.\n"
            "No se ejecutó ninguna operación."
        )

    if best["candidate"]:
        candidate = best["candidate"]

        if candidate == "CALL":
            candidate_text = "🟡 CALL — SUBE"
        else:
            candidate_text = "🟡 PUT — BAJA"

        return (
            "⚠️ ANÁLISIS TERMINADO\n\n"
            f"💹 Par con mejor puntuación: {asset}\n\n"
            "📊 RESULTADO POR TEMPORALIDAD\n"
            f"{timeframe_text}\n\n"
            "🔎 MEJOR CANDIDATO EXPLORATORIO\n"
            f"{candidate_text}\n\n"
            "❗ No alcanzó confirmaciones suficientes.\n"
            "No debe tratarse como entrada operable.\n"
            f"🕒 Hora: {now} Santo Domingo"
        )

    return (
        "⚠️ ANÁLISIS TERMINADO\n\n"
        "No se encontró un candidato con datos "
        "e indicadores suficientes.\n\n"
        "No se inventará una dirección."
    )


# =============== TELEGRAM ===============

async def start_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "🤖 QUOTEX BPG AI\n\n"
        "Análisis de activos OTC.\n\n"
        "/analizar - Análisis de 60 segundos\n"
        "/estado - Estado del bot"
    )


async def estado_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    await update.message.reply_text(
        "🟢 Bot activo.\n"
        "Conexión: se comprueba al analizar.\n"
        "Cuenta Quotex: DEMO.\n"
        "Temporalidades: M10 / M5 / M1.\n"
        "Operaciones automáticas: DESACTIVADAS."
    )


async def countdown(message, start_time):
    while True:
        elapsed = time.monotonic() - start_time
        remaining = max(
            0,
            ANALYSIS_SECONDS - int(elapsed),
        )

        try:
            await message.edit_text(
                "🔎 ANÁLISIS OTC EN CURSO\n\n"
                f"⏳ Tiempo restante: {remaining} segundos\n"
                "📊 Temporalidades: M10 / M5 / M1\n"
                "📈 Indicadores: EMA / RSI / MACD\n"
                "🕯️ Análisis de acción del precio"
            )

        except Exception as error:
            log.warning(
                "No se pudo actualizar el contador: %s",
                error,
            )

        if remaining <= 0:
            break

        await asyncio.sleep(min(5, remaining))


async def analizar_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    if analysis_lock.locked():
        await update.message.reply_text(
            "Ya existe un análisis en curso. "
            "Espera a que termine."
        )
        return

    async with analysis_lock:
        status_message = await update.message.reply_text(
            "⏳ Conectando con Quotex..."
        )

        client = None
        timer_message = None
        timer_task = None

        best_confirmed = None
        best_candidate = None

        try:
            client = await connect_quotex()

            assets = await get_otc_assets(client)

            start_time = time.monotonic()
            deadline = start_time + ANALYSIS_SECONDS

            timer_message = await update.message.reply_text(
                "🔎 Preparando análisis OTC..."
            )

            timer_task = asyncio.create_task(
                countdown(timer_message, start_time)
            )

            await status_message.edit_text(
                "🟢 Conectado y autenticado en Quotex.\n"
                f"Activos OTC encontrados: {len(assets)}.\n"
                "Comenzando análisis de datos..."
            )

            for asset in assets:
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    break

                await status_message.edit_text(
                    "📊 ANALIZANDO MERCADO OTC\n\n"
                    f"Par actual: {asset}\n"
                    "Temporalidades: M10 / M5 / M1\n"
                    "Indicadores: EMA / RSI / MACD"
                )

                try:
                    analysis = await asyncio.wait_for(
                        analyze_asset(client, asset),
                        timeout=min(22, remaining),
                    )

                    if analysis["direction"]:
                        if (
                            best_confirmed is None
                            or (
                                analysis["confirmations"],
                                analysis["total_score"],
                            ) > (
                                best_confirmed["confirmations"],
                                best_confirmed["total_score"],
                            )
                        ):
                            best_confirmed = analysis

                    elif analysis["candidate"]:
                        if (
                            best_candidate is None
                            or analysis["total_score"]
                            > best_candidate["total_score"]
                        ):
                            best_candidate = analysis

                except asyncio.TimeoutError:
                    log.warning(
                        "Tiempo agotado analizando activo %s",
                        asset,
                    )

                except Exception:
                    log.exception(
                        "Error analizando activo %s",
                        asset,
                    )

            remaining = deadline - time.monotonic()

            if remaining > 0:
                await asyncio.sleep(remaining)

            if timer_task:
                await timer_task
                timer_task = None

            best = best_confirmed or best_candidate

            if best:
                result = format_analysis_result(best)
            else:
                now = datetime.now(TZ).strftime("%H:%M:%S")

                result = (
                    "⚠️ ANÁLISIS TERMINADO\n\n"
                    "No se recibieron suficientes datos "
                    "para construir una señal o candidato.\n\n"
                    "No se inventará ninguna señal.\n"
                    f"🕒 Hora: {now} Santo Domingo"
                )

            await status_message.edit_text(result)

        except Exception as error:
            log.exception("Error durante el análisis")

            await status_message.edit_text(
                "❌ No se pudo completar el análisis.\n\n"
                f"Motivo: {str(error)[:400]}\n"
                "No se generó ninguna señal."
            )

        finally:
            if timer_task:
                timer_task.cancel()

                try:
                    await timer_task
                except asyncio.CancelledError:
                    pass

            if client:
                try:
                    await client.close()
                except Exception:
                    log.exception(
                        "Error cerrando conexión Quotex"
                    )


# =============== WEBHOOK RENDER ===============

app.add_handler(CommandHandler("start", start_command))
app.add_handler(CommandHandler("analizar", analizar_command))
app.add_handler(CommandHandler("estado", estado_command))


async def http_response(writer, status, body):
    data = body.encode("utf-8")

    writer.write(
        (
            f"HTTP/1.1 {status}\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(data)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + data
    )

    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def handle_http(reader, writer):
    try:
        request_line = await asyncio.wait_for(
            reader.readline(),
            timeout=10,
        )

        parts = (
            request_line.decode("latin-1")
            .strip()
            .split()
        )

        if len(parts) != 3:
            await http_response(
                writer,
                "400 Bad Request",
                "Bad request",
            )
            return

        method, path, _ = parts
        headers = {}

        while True:
            line = await reader.readline()

            if line in (b"\r\n", b"\n", b""):
                break

            decoded = line.decode("latin-1")

            if ":" in decoded:
                key, value = decoded.split(":", 1)
                headers[key.strip().lower()] = value.strip()

        if method == "GET" and path in (
            "/",
            "/health",
            "/healthz",
        ):
            await http_response(writer, "200 OK", "OK")
            return

        if method != "POST" or path != "/telegram":
            await http_response(
                writer,
                "404 Not Found",
                "Not found",
            )
            return

        supplied_secret = headers.get(
            "x-telegram-bot-api-secret-token",
            "",
        )

        if supplied_secret != WEBHOOK_SECRET:
            await http_response(
                writer,
                "403 Forbidden",
                "Forbidden",
            )
            return

        content_length = int(
            headers.get("content-length", "0")
        )

        if content_length <= 0 or content_length > 1_000_000:
            await http_response(
                writer,
                "400 Bad Request",
                "Invalid body",
            )
            return

        body = await asyncio.wait_for(
            reader.readexactly(content_length),
            timeout=10,
        )

        data = json.loads(body.decode("utf-8"))

        telegram_update = Update.de_json(
            data,
            app.bot,
        )

        if telegram_update:
            await app.update_queue.put(telegram_update)

        await http_response(writer, "200 OK", "OK")

    except Exception:
        log.exception("Error procesando solicitud HTTP")

        try:
            await http_response(
                writer,
                "500 Internal Server Error",
                "Error",
            )
        except Exception:
            pass


async def main():
    if not WEBHOOK_SECRET:
        raise RuntimeError(
            "Falta TELEGRAM_WEBHOOK_SECRET"
        )

    await app.initialize()
    await app.start()

    server = await asyncio.start_server(
        handle_http,
        "0.0.0.0",
        PORT,
    )

    await app.bot.set_webhook(
        url=BASE_URL + "/telegram",
        secret_token=WEBHOOK_SECRET,
        allowed_updates=["message"],
    )

    log.info("Bot iniciado.")
    log.info("Servidor HTTP en puerto %s", PORT)

    try:
        async with server:
            await server.serve_forever()

    finally:
        await app.bot.delete_webhook()
        await app.stop()
        await app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())

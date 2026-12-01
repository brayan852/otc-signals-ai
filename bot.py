
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("quotex_bot")

app = Application.builder().token(TOKEN).updater(None).build()
analysis_lock = asyncio.Lock()


# =============== INDICADORES ===============

def ema(values, period):
    if len(values) < period:
        return None

    multiplier = 2 / (period + 1)
    result = sum(values[:period]) / period

    for value in values[period:]:
        result = value * multiplier + result * (1 - multiplier)

    return result


def rsi(values, period=14):
    if len(values) < period + 1:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    recent = changes[-period:]
    gains = [max(x, 0) for x in recent]
    losses = [abs(min(x, 0)) for x in recent]

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd_direction(values):
    if len(values) < 35:
        return None

    fast = ema(values, 12)
    slow = ema(values, 26)

    if fast is None or slow is None:
        return None

    return "CALL" if fast > slow else "PUT"


def analyze_candles(candles):
    if not isinstance(candles, list) or len(candles) < 36:
        return None

    try:
        closes = [
            float(candle["close"])
            for candle in candles
        ]

        # Excluir la última vela, que puede estar abierta.
        closes = closes[:-1]

        fast = ema(closes, 9)
        slow = ema(closes, 21)
        momentum = rsi(closes)
        macd = macd_direction(closes)

        if any(x is None for x in (fast, slow, momentum, macd)):
            return None

        if fast > slow and momentum > 52 and macd == "CALL":
            return "CALL"

        if fast < slow and momentum < 48 and macd == "PUT":
            return "PUT"

        return None

    except (KeyError, TypeError, ValueError):
        return None


# =============== CONEXIÓN QUOTEX ===============

async def connect_quotex():
    client = Quotex(
        email=QX_EMAIL,
        password=QX_PASSWORD,
        host="qxbroker.com",
        lang="es",
    )

    # Configurar demo ANTES de conectar.
    client.account_is_demo = 1

    connected, reason = await client.connect()

    if not connected:
        await client.close()
        raise ConnectionError(str(reason))

    return client


async def get_otc_assets(client):
    assets_data = await client.get_all_assets()

    if not isinstance(assets_data, dict):
        raise RuntimeError("Quotex no devolvió una lista válida de activos.")

    assets = [
        name
        for name in assets_data.keys()
        if isinstance(name, str)
        and "_otc" in name.lower()
    ]

    if not assets:
        raise RuntimeError("No se encontraron activos OTC disponibles.")

    return assets


async def get_timeframe_signal(client, asset, period):
    candles = await asyncio.wait_for(
        client.get_candles(
            asset,
            time.time(),
            period * 80,
            period,
            timeout=6,
        ),
        timeout=8,
    )

    return analyze_candles(candles)


async def analyze_asset(client, asset):
    results = {}

    for period in (600, 300, 60):
        try:
            results[period] = await get_timeframe_signal(
                client,
                asset,
                period,
            )
        except Exception as error:
            log.warning(
                "Error en %s temporalidad %s: %s",
                asset,
                period,
                error,
            )
            results[period] = None

    calls = sum(value == "CALL" for value in results.values())
    puts = sum(value == "PUT" for value in results.values())

    if calls >= 2 and puts == 0:
        return {
            "asset": asset,
            "direction": "CALL",
            "confirmations": calls,
        }

    if puts >= 2 and calls == 0:
        return {
            "asset": asset,
            "direction": "PUT",
            "confirmations": puts,
        }

    return None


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
        "Modo Quotex: DEMO.\n"
        "Operaciones automáticas: DESACTIVADAS."
    )


async def countdown(message, start_time):
    while True:
        elapsed = time.monotonic() - start_time
        remaining = max(0, 60 - int(elapsed))

        try:
            await message.edit_text(
                "🔎 ANÁLISIS OTC EN CURSO\n\n"
                f"⏳ Tiempo restante: {remaining} segundos\n"
                "📊 Temporalidades: M10 / M5 / M1\n"
                "📈 Indicadores: EMA / RSI / MACD"
            )
        except Exception as error:
            log.warning("No se pudo actualizar el contador: %s", error)

        if remaining <= 0:
            break

        await asyncio.sleep(min(5, remaining))


async def analizar_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    if analysis_lock.locked():
        await update.message.reply_text(
            "Ya existe un análisis en curso. Espera a que termine."
        )
        return

    async with analysis_lock:
        status_message = await update.message.reply_text(
            "⏳ Conectando con Quotex..."
        )

        client = None
        timer_message = None
        timer_task = None
        best_signal = None

        try:
            client = await connect_quotex()

            assets = await get_otc_assets(client)

            # Los 60 segundos comienzan después de conectar
            # y obtener la lista de activos.
            start_time = time.monotonic()
            deadline = start_time + 60

            timer_message = await update.message.reply_text(
                "🔎 Preparando análisis OTC..."
            )

            timer_task = asyncio.create_task(
                countdown(timer_message, start_time)
            )

            await status_message.edit_text(
                f"🟢 Conectado a Quotex.\n"
                f"Activos OTC encontrados: {len(assets)}.\n"
                "Analizando datos reales..."
            )

            for asset in assets:
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    break

                await status_message.edit_text(
                    "📊 ANALIZANDO MERCADO OTC\n\n"
                    f"Par actual: {asset}\n"
                    "Temporalidades: M10 / M5 / M1"
                )

                try:
                    signal = await asyncio.wait_for(
                        analyze_asset(client, asset),
                        timeout=min(10, remaining),
                    )

                    if signal:
                        if (
                            best_signal is None
                            or signal["confirmations"]
                            > best_signal["confirmations"]
                        ):
                            best_signal = signal

                except asyncio.TimeoutError:
                    log.warning("Tiempo agotado analizando %s", asset)

                except Exception:
                    log.exception("Error analizando %s", asset)

            remaining = deadline - time.monotonic()

            if remaining > 0:
                await asyncio.sleep(remaining)

            if timer_task:
                await timer_task
                timer_task = None

            now = datetime.now(TZ).strftime("%H:%M:%S")

            if best_signal:
                direction = (
                    "🟢 SUBE (CALL)"
                    if best_signal["direction"] == "CALL"
                    else "🔴 BAJA (PUT)"
                )

                result = (
                    "✅ ANÁLISIS TERMINADO\n\n"
                    f"💹 Par: {best_signal['asset']}\n"
                    f"📍 Dirección: {direction}\n"
                    f"📊 Confirmaciones: "
                    f"{best_signal['confirmations']}/3\n"
                    f"🕒 Hora: {now} Santo Domingo\n\n"
                    "⏱ Temporalidad objetivo: M10\n"
                    "⚠️ Resultado técnico, no garantía.\n"
                    "No se ejecutó ninguna operación."
                )
            else:
                result = (
                    "⚠️ ANÁLISIS TERMINADO\n\n"
                    "No se encontró una señal con confirmación "
                    "suficiente en los datos recibidos.\n\n"
                    "No se inventará ninguna señal."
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
                    log.exception("Error cerrando Quotex")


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

        parts = request_line.decode("latin-1").strip().split()

        if len(parts) != 3:
            await http_response(writer, "400 Bad Request", "Bad request")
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

        if method == "GET" and path in ("/", "/health", "/healthz"):
            await http_response(writer, "200 OK", "OK")
            return

        if method != "POST" or path != "/telegram":
            await http_response(writer, "404 Not Found", "Not found")
            return

        supplied_secret = headers.get(
            "x-telegram-bot-api-secret-token",
            "",
        )

        if supplied_secret != WEBHOOK_SECRET:
            await http_response(writer, "403 Forbidden", "Forbidden")
            return

        content_length = int(headers.get("content-length", "0"))

        if content_length <= 0 or content_length > 1_000_000:
            await http_response(writer, "400 Bad Request", "Invalid body")
            return

        body = await asyncio.wait_for(
            reader.readexactly(content_length),
            timeout=10,
        )

        data = json.loads(body.decode("utf-8"))
        telegram_update = Update.de_json(data, app.bot)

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
        raise RuntimeError("Falta TELEGRAM_WEBHOOK_SECRET")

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

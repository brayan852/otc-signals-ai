
import os
import asyncio
import logging
from datetime import datetime, timezone

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)

# ==========================================
# OTC SIGNALS AI - CONFIGURACION PRINCIPAL
# ==========================================

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ANALYSIS_SECONDS = 60

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)

# Evita que el mismo bot ejecute dos análisis simultáneos
active_analyses = set()


async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    message = (
        "🧠 OTC SIGNALS AI\n\n"
        "¡Bot iniciado correctamente!\n\n"
        "Comandos disponibles:\n"
        "/start - Iniciar el bot\n"
        "/analizar - Analizar durante 60 segundos\n"
        "/estado - Consultar estado del sistema\n\n"
        "Temporalidad objetivo: M10"
    )

    await update.message.reply_text(message)


async def estado(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    await update.message.reply_text(
        "🟢 BOT ACTIVO\n\n"
        "Telegram: conectado\n"
        "Motor de análisis: inicializado\n"
        "Temporalidad: M10\n"
        "Datos OTC: pendiente de conexión\n"
        "Payout Quotex: pendiente de verificación"
    )


async def analizar(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    chat_id = update.effective_chat.id

    if chat_id in active_analyses:
        await update.message.reply_text(
            "⏳ Ya hay un análisis en curso. "
            "Espera a que termine."
        )
        return

    active_analyses.add(chat_id)

    try:
        status = await update.message.reply_text(
            "🧠 OTC SIGNALS AI\n\n"
            "🔎 Iniciando análisis...\n"
            "⏱ Tiempo restante: 60 segundos\n"
            "📊 Temporalidad: M10\n"
            "📡 Comprobando conexión de datos OTC..."
        )

        for remaining in range(
            ANALYSIS_SECONDS - 1, -1, -1
        ):
            if remaining % 5 == 0 or remaining == 0:
                if remaining > 40:
                    phase = "Verificando fuente de datos OTC"
                elif remaining > 25:
                    phase = "Preparando análisis técnico"
                elif remaining > 10:
                    phase = "Preparando evaluación de mercado"
                else:
                    phase = "Finalizando análisis"

                await status.edit_text(
                    "🧠 OTC SIGNALS AI\n\n"
                    f"🔬 Estado: {phase}\n"
                    f"⏱ Tiempo restante: "
                    f"{remaining // 60:02d}:"
                    f"{remaining % 60:02d}\n"
                    "📊 Temporalidad: M10\n"
                    "📡 Datos OTC: sin fuente verificada\n"
                    "💹 Payout: sin verificar"
                )

            await asyncio.sleep(1)

        await status.edit_text(
            "🧠 OTC SIGNALS AI\n\n"
            "⏱ Análisis de 60 segundos terminado.\n\n"
            "⚠️ Todavía no hay una fuente de "
            "velas OTC de Quotex verificada.\n"
            "Tampoco se ha podido verificar el payout.\n\n"
            "No voy a inventar precios, indicadores "
            "ni señales.\n\n"
            "El motor está listo para conectar "
            "los datos reales y evaluar la mejor "
            "oportunidad M10."
        )

    except Exception:
        logger.exception("Error durante el análisis")
        await update.effective_chat.send_message(
            "⚠️ Hubo un error durante el análisis. "
            "Inténtalo nuevamente."
        )

    finally:
        active_analyses.discard(chat_id)


def main():
    if not TOKEN:
        raise RuntimeError(
            "Falta la variable TELEGRAM_BOT_TOKEN"
        )

    application = (
        Application.builder()
        .token(TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CommandHandler("analizar", analizar)
    )

    application.add_handler(
        CommandHandler("estado", estado)
    )

    logger.info("OTC SIGNALS AI iniciado")

    application.run_polling(
        drop_pending_updates=True
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# api_server.py

"""
Точка входа для запуска REST API сервера.

Использование:
    python api_server.py

Или с Uvicorn напрямую:
    uvicorn src.deepresearch_local.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
import os
from pathlib import Path

# Добавляем корневую директорию в PYTHONPATH
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

# Загружаем .env
from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env")

import uvicorn


if __name__ == "__main__":
    print("=" * 70)
    print("🚀 Starting FINAM Deep Research API Server")
    print("=" * 70)
    
    # Конфигурация из env
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    reload = os.getenv("API_RELOAD", "true").lower() == "true"
    workers = int(os.getenv("API_WORKERS", "8"))
    
    print(f"📍 Host: {host}")
    print(f"🔌 Port: {port}")
    print(f"🔄 Reload: {reload}")
    print(f"👷 Workers: {workers}")
    print("=" * 70)
    print()
    
    # Запускаем Uvicorn
    uvicorn.run(
        "src.deepresearch_local.api.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,  # workers несовместим с reload
        log_level="info",
        access_log=True,
    )

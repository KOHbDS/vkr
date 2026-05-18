# utils/checkpointer.py

"""
SQLite checkpointer для LangGraph с поддержкой Docker.
"""

import os
import sqlite3
from pathlib import Path
from typing import Optional

# Опциональный импорт
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    CHECKPOINTER_AVAILABLE = True
except ImportError:
    CHECKPOINTER_AVAILABLE = False
    SqliteSaver = None


def get_checkpointer(db_path: str = None) -> Optional[SqliteSaver]:
    """
    Создаёт SQLite checkpointer для сохранения состояния графа.
    
    Args:
        db_path: Путь к БД. Если None, использует из env или дефолт.
    
    Returns:
        SqliteSaver instance или None если пакет не установлен
    
    Использование:
        checkpointer = get_checkpointer()
        graph = builder.compile(checkpointer=checkpointer)
    """
    if not CHECKPOINTER_AVAILABLE:
        print("⚠️ langgraph-checkpoint-sqlite не установлен. Checkpointer отключен.")
        print("   Установите: pip install langgraph-checkpoint-sqlite")
        return None
    
    if db_path is None:
        db_path = os.getenv("DR_CHECKPOINT_DB_PATH", "./data/checkpoints.db")
    
    # Создаём директорию если не существует
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Создаём connection и передаём в SqliteSaver
    conn = sqlite3.connect(
        str(db_file),
        check_same_thread=False  # важно для многопоточности
    )
    
    checkpointer = SqliteSaver(conn)
    
    print(f"✅ Checkpointer initialized: {db_path}")
    
    return checkpointer


def clear_checkpoints(db_path: str = None):
    """
    Очистить все checkpoints (для тестирования).
    
    Args:
        db_path: Путь к БД
    """
    if db_path is None:
        db_path = os.getenv("DR_CHECKPOINT_DB_PATH", "./data/checkpoints.db")
    
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()
        print(f"🗑️ Checkpoints cleared: {db_path}")
    else:
        print(f"⚠️ DB file not found: {db_path}")

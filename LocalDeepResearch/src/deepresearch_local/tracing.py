# tracing.py

"""
Подключение к существующему Phoenix серверу для трейсинга.
"""

import os
from typing import Optional
from contextlib import contextmanager


# ═══════════════════════════════════════════════════════════════════════════
# ГЛОБАЛЬНЫЙ ФЛАГ ДЛЯ ПРЕДОТВРАЩЕНИЯ ПОВТОРНОЙ ИНИЦИАЛИЗАЦИИ
# ═══════════════════════════════════════════════════════════════════════════

_PHOENIX_INITIALIZED = False
_PHOENIX_URL = None


def setup_phoenix(port: int = 6006) -> Optional[str]:
    """
    Подключается к СУЩЕСТВУЮЩЕМУ Phoenix серверу (один раз).
    
    Повторные вызовы возвращают сохраненный URL без re-initialization.
    
    Returns:
        URL Phoenix UI или None если отключено
    """
    global _PHOENIX_INITIALIZED, _PHOENIX_URL
    
    # 🔥 ЗАЩИТА: если уже инициализирован - возвращаем URL
    if _PHOENIX_INITIALIZED:
        return _PHOENIX_URL
    
    phoenix_enabled = os.getenv("PHOENIX_ENABLED", "true").lower() == "true"
    
    if not phoenix_enabled:
        return None
    
    try:
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor
        
        phoenix_url = f"http://localhost:{port}"
        
        # Подключаемся к существующему серверу (только один раз!)
        tracer_provider = register(
            project_name="finam-deepresearch",
            endpoint=f"{phoenix_url}/v1/traces"
        )
        
        # Инструментирование LangChain (только один раз!)
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        
        # 🔥 СОХРАНЯЕМ СОСТОЯНИЕ
        _PHOENIX_INITIALIZED = True
        _PHOENIX_URL = phoenix_url
        
        return phoenix_url
        
    except Exception as e:
        print(f"⚠️ Phoenix setup failed: {e}")
        return None


def is_phoenix_enabled() -> bool:
    """Проверить включен ли Phoenix."""
    return _PHOENIX_INITIALIZED


def get_phoenix_url() -> Optional[str]:
    """Получить URL Phoenix (если инициализирован)."""
    return _PHOENIX_URL if _PHOENIX_INITIALIZED else None


@contextmanager
def tracing(enabled: bool = True, port: int = 6006):
    """
    Контекстный менеджер для управления трейсингом.
    
    Usage:
        with tracing():
            graph.invoke(...)
    """
    phoenix_url = None
    
    if enabled:
        phoenix_url = setup_phoenix(port=port)
    
    try:
        yield phoenix_url
    finally:
        pass

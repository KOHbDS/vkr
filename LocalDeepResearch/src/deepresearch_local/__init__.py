"""
FINAM Deep Research Local - Агентный граф для исследования кода и документации.
"""

__version__ = "1.0.0"

from dotenv import load_dotenv
import os
from pathlib import Path

# Загрузка .env
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# Экспорты для удобного импорта
from .configuration import Configuration
from .state import SummaryState, SummaryStateInput, SummaryStateOutput
from .tracing import tracing

__all__ = [
    "Configuration",
    "SummaryState",
    "SummaryStateInput",
    "SummaryStateOutput",
    "tracing",
    "__version__",
]

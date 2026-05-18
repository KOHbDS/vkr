# loggers/deep_research_logger.py

"""
Основной logger для Deep Researcher (session logs).
Структура: ./data/YYYY-MM-DD/run_<session_id>.jsonl
"""

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any


_write_lock = threading.Lock()


def get_log_path(session_id: str, base_dir: str = "./data") -> str:
    """
    Создать путь к лог-файлу с датированной структурой.
    Формат: BASE_DIR/YYYY-MM-DD/run_<session_id>.jsonl
    """
    today = datetime.utcnow().strftime("%Y-%m-%d")
    log_dir = Path(base_dir) / today
    log_dir.mkdir(parents=True, exist_ok=True)
    return str(log_dir / f"run_{session_id}.jsonl")


def ensure_parent_dir(path: str) -> None:
    """Создать родительскую директорию если не существует."""
    d = Path(path).parent
    if d:
        d.mkdir(parents=True, exist_ok=True)


def save_jsonl_threadsafe(items: List[Dict[str, Any]], path: str) -> None:
    """Потокобезопасная запись в JSONL."""
    if not items:
        return
    ensure_parent_dir(path)
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")


class DeepResearchLogger:
    """Основной логгер для сессии Deep Researcher."""
    
    def __init__(self, enable: bool, base_dir: str = "./data", session_id: str = None):
        self.enable = enable
        
        if not session_id:
            raise ValueError("session_id обязателен для DeepResearchLogger!")
        
        self.session_id = session_id
        self.path = get_log_path(self.session_id, base_dir) if enable else None
        
        if self.enable:
            ensure_parent_dir(self.path)
            # Логируем метаданные запуска (один раз)
            self.log("_system", "run_started", {
                "session_id": self.session_id,
                "log_file": self.path
            })

    def _ts(self) -> str:
        """Текущий timestamp."""
        return datetime.utcnow().isoformat() + "Z"

    def log(self, node: str, event: str, payload: Dict[str, Any]) -> None:
        """Базовый метод логирования."""
        if not self.enable:
            return
        rec = {
            "ts": self._ts(),
            "session_id": self.session_id,
            "node": node,
            "event": event,
            **payload,
        }
        save_jsonl_threadsafe([rec], self.path)

    def log_llm_invoke(self, node: str, messages: List[Dict[str, Any]], result: Dict[str, Any], stage: str, iteration: int):
        """Логировать вызов LLM."""
        self.log(node, "llm.invoke", {
            "stage": stage,
            "iteration": iteration,
            "messages": messages,
            "result": result
        })

    def log_tool_call(self, node: str, tool_name: str, args: Dict[str, Any], output: Any, call_id: Optional[str], iteration: int):
        """Логировать вызов tool."""
        self.log(node, "tool.call", {
            "iteration": iteration,
            "tool": {"name": tool_name, "args": args, "id": call_id},
            "output": output
        })

    def log_state_delta(self, node: str, delta: Dict[str, Any], iteration: int):
        """Логировать изменение состояния."""
        self.log(node, "state.delta", {"iteration": iteration, "delta": delta})

# loggers/jsonl_logger.py

"""
JSONL logger для UI runs.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class JSONLLogger:
    """Логгер для записи событий в JSONL формате."""
    
    def __init__(self, base_dir: str = "./dr_ui_runs"):
        self.base_dir = Path(base_dir)
        
    def get_log_path(self, session_id: str) -> Path:
        """Создаём путь вида BASE_DIR/YYYY-MM-DD/run_<uid>.jsonl."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        folder = self.base_dir / today
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"run_{session_id}.jsonl"
    
    def log_event(self, session_id: str, event: dict):
        """Записываем событие в JSONL."""
        log_path = self.get_log_path(session_id)
        event["ts"] = datetime.utcnow().isoformat()
        
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

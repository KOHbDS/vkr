# api/storage.py

"""
In-memory хранилище задач с thread-safe операциями.
Для production можно заменить на Redis.
"""

import threading
from typing import Dict, List, Optional
from datetime import datetime
from .models import ResearchTaskStatus, ResearchTaskResult


class TaskStorage:
    """Thread-safe in-memory хранилище задач."""
    
    def __init__(self):
        self._tasks: Dict[str, Dict] = {}
        self._lock = threading.Lock()
    
    def create_task(self, task_id: str, question: str, params: Dict) -> None:
        """Создать новую задачу."""
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "question": question,
                "params": params,
                "status": "pending",
                "progress": 0.0,
                "current_node": None,
                "created_at": datetime.utcnow(),
                "started_at": None,
                "completed_at": None,
                "error": None,
                "total_iterations": 0,
                "log": [],
                "trajectory": [],
                "final_answer": None,
                "task_results": {},
                "thread_id": None,
                "trace_id": None,
                "research_storage": [],
            }
    
    def get_task(self, task_id: str) -> Optional[Dict]:
        """Получить задачу по ID."""
        with self._lock:
            return self._tasks.get(task_id)
    
    def update_task(self, task_id: str, **updates) -> None:
        """Обновить поля задачи."""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id].update(updates)
    
    def append_log(self, task_id: str, entry: str) -> None:
        """Добавить запись в лог."""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["log"].append(entry)
    
    def append_trajectory(self, task_id: str, node: str) -> None:
        """Добавить узел в траекторию."""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["trajectory"].append(node)
    
    def list_tasks(self, user_id: Optional[str] = None) -> List[Dict]:
        """Получить список всех задач (опционально по user_id)."""
        with self._lock:
            tasks = list(self._tasks.values())
            
            if user_id:
                tasks = [t for t in tasks if t.get("params", {}).get("user_id") == user_id]
            
            # Сортируем по времени создания (новые первые)
            tasks.sort(key=lambda x: x["created_at"], reverse=True)
            
            return tasks
    
    def delete_task(self, task_id: str) -> bool:
        """Удалить задачу."""
        with self._lock:
            if task_id in self._tasks:
                del self._tasks[task_id]
                return True
            return False
    
    def get_stats(self) -> Dict[str, int]:
        """Получить статистику по задачам."""
        with self._lock:
            tasks = list(self._tasks.values())
            
            return {
                "total": len(tasks),
                "pending": sum(1 for t in tasks if t["status"] == "pending"),
                "running": sum(1 for t in tasks if t["status"] == "running"),
                "completed": sum(1 for t in tasks if t["status"] == "completed"),
                "failed": sum(1 for t in tasks if t["status"] == "failed"),
            }


# Глобальный singleton
_storage = TaskStorage()

def get_storage() -> TaskStorage:
    """Получить глобальное хранилище."""
    return _storage

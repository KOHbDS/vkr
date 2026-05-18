# api/main.py

"""
FastAPI сервер для Deep Researcher.
Поддерживает параллельное выполнение множественных запросов.
"""

import uuid
import time
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .models import (
    ResearchRequest,
    ResearchTaskCreated,
    ResearchTaskStatus,
    ResearchTaskResult,
    TaskListResponse,
    HealthResponse,
    ErrorResponse
)
from .storage import get_storage
from .executor import submit_task, cancel_task, get_active_tasks_count


# ═══════════════════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="FINAM Deep Research API",
    description="REST API для глубокого исследования кода и документации",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware для разработки
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене ограничить конкретными доменами
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Время запуска сервера
_START_TIME = time.time()

# 🔥 ГЛОБАЛЬНАЯ ИНИЦИАЛИЗАЦИЯ PHOENIX (один раз при старте)
_PHOENIX_URL = None


# ═══════════════════════════════════════════════════════════════════════════
# EXCEPTION HANDLERS
# ═══════════════════════════════════════════════════════════════════════════

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Обработчик HTTP исключений."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.__class__.__name__,
            "message": exc.detail,
            "details": None
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Обработчик общих исключений."""
    return JSONResponse(
        status_code=500,
        content={
            "error": exc.__class__.__name__,
            "message": str(exc),
            "details": None
        }
    )


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINTS: Health & Info
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/", response_model=dict)
async def root():
    """Корневой endpoint с информацией о сервисе."""
    return {
        "service": "FINAM Deep Research API",
        "version": "1.0.0",
        "status": "healthy",
        "phoenix_enabled": _PHOENIX_URL is not None,
        "phoenix_url": _PHOENIX_URL,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Проверка здоровья сервиса.
    
    Возвращает статус сервиса и метрики.
    """
    storage = get_storage()
    stats = storage.get_stats()
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=time.time() - _START_TIME,
        active_tasks=stats["running"],
        total_tasks=stats["total"]
    )

# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINTS: Task Management
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/api/v1/research", response_model=ResearchTaskCreated, status_code=202)
async def create_research_task(request: ResearchRequest):
    """
    Создать задачу на исследование.
    
    Задача выполняется асинхронно в background.
    Используйте `task_id` для отслеживания статуса.
    
    **Пример:**
    ```bash
    curl -X POST "http://localhost:8000/api/v1/research" \\
         -H "Content-Type: application/json" \\
         -d '{
           "question": "Как работает авторизация?",
           "graph": "graph_simple",
           "model": "FinamMiniMax2_1",
           "tools": ["PodCodeSearchTool"]
         }'
    ```
    
    **Response:**
    ```json
    {
      "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "status": "pending",
      "message": "Task created successfully",
      "status_url": "/api/v1/research/a1b2c3d4.../status",
      "result_url": "/api/v1/research/a1b2c3d4.../result"
    }
    ```
    """
    storage = get_storage()
    
    # Генерируем уникальный ID
    task_id = str(uuid.uuid4())
    
    # Подготавливаем параметры
    params = {
        "graph": request.graph,
        "model": request.model,
        "openrouter_model": request.openrouter_model,
        "openrouter_api_key": request.openrouter_api_key,
        "tools": request.tools,
        "max_queries_per_task": request.max_queries_per_task,
        "max_iterations_per_task": request.max_iterations_per_task,
        "enable_phoenix": request.enable_phoenix,
        "user_id": request.user_id,
        "priority": request.priority,
    }
    
    # Создаем задачу в storage
    storage.create_task(task_id, request.question, params)
    
    # Запускаем в background
    submit_task(task_id, request.question, params)
    
    return ResearchTaskCreated(
        task_id=task_id,
        status="pending",
        message="Task created successfully",
        status_url=f"/api/v1/research/{task_id}/status",
        result_url=f"/api/v1/research/{task_id}/result"
    )


@app.get("/api/v1/research/{task_id}/status", response_model=ResearchTaskStatus)
async def get_task_status(task_id: str):
    """
    Получить статус выполнения задачи.
    
    Возвращает текущий статус, прогресс и последние логи.
    
    **Статусы:**
    - `pending` - задача в очереди
    - `running` - задача выполняется
    - `completed` - задача завершена
    - `failed` - задача провалилась с ошибкой
    
    **Пример:**
    ```bash
    curl "http://localhost:8000/api/v1/research/{task_id}/status"
    ```
    """
    storage = get_storage()
    task = storage.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    # Последние 10 строк лога
    log_preview = task["log"][-10:] if task["log"] else []
    
    return ResearchTaskStatus(
        task_id=task["task_id"],
        status=task["status"],
        progress=task["progress"],
        current_node=task["current_node"],
        question=task["question"],
        created_at=task["created_at"],
        started_at=task["started_at"],
        completed_at=task["completed_at"],
        error=task["error"],
        total_iterations=task["total_iterations"],
        log_preview=log_preview
    )


@app.get("/api/v1/research/{task_id}/result", response_model=ResearchTaskResult)
async def get_task_result(task_id: str):
    """
    Получить результат выполнения задачи.
    
    Доступен только для задач со статусом `completed` или `failed`.
    
    Возвращает:
    - Финальный ответ
    - Структурированные результаты по задачам
    - Полный лог выполнения
    - Траекторию выполнения графа
    - Trace ID для детального трейсинга (если Phoenix включен)
    
    **Пример:**
    ```bash
    curl "http://localhost:8000/api/v1/research/{task_id}/result"
    ```
    """
    storage = get_storage()
    task = storage.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    # Проверяем что задача завершена
    if task["status"] not in ["completed", "failed"]:
        raise HTTPException(
            status_code=400,
            detail=f"Task is not completed yet (status: {task['status']}). Use /status endpoint to track progress."
        )
    
    return ResearchTaskResult(
        task_id=task["task_id"],
        status=task["status"],
        progress=task["progress"],
        current_node=task["current_node"],
        question=task["question"],
        created_at=task["created_at"],
        started_at=task["started_at"],
        completed_at=task["completed_at"],
        error=task["error"],
        total_iterations=task["total_iterations"],
        log_preview=task["log"][-10:] if task["log"] else [],
        final_answer=task["final_answer"],
        task_results=task["task_results"],
        thread_id=task["thread_id"],
        trace_id=task["trace_id"],
        full_log=task["log"],
        trajectory=task["trajectory"],
        research_storage=task["research_storage"],
    )


@app.delete("/api/v1/research/{task_id}", status_code=204)
async def cancel_research_task(task_id: str):
    """
    Отменить выполнение задачи.
    
    Работает только для задач в статусе `pending` или `running`.
    
    **Пример:**
    ```bash
    curl -X DELETE "http://localhost:8000/api/v1/research/{task_id}"
    ```
    """
    storage = get_storage()
    task = storage.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    if task["status"] not in ["pending", "running"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot cancel task with status: {task['status']}"
        )
    
    # Пытаемся отменить
    cancelled = cancel_task(task_id)
    
    if not cancelled:
        raise HTTPException(
            status_code=400,
            detail="Task is already running and cannot be cancelled"
        )
    
    return None  # 204 No Content


@app.get("/api/v1/research", response_model=TaskListResponse)
async def list_tasks(
    user_id: Optional[str] = Query(None, description="Фильтр по user_id"),
    status: Optional[str] = Query(None, description="Фильтр по статусу"),
    limit: int = Query(100, ge=1, le=1000, description="Максимум задач"),
    offset: int = Query(0, ge=0, description="Смещение для пагинации")
):
    """
    Получить список задач.
    
    Поддерживает фильтрацию по `user_id` и `status`, а также пагинацию.
    
    **Пример:**
    ```bash
    # Все задачи
    curl "http://localhost:8000/api/v1/research"
    
    # Только running задачи
    curl "http://localhost:8000/api/v1/research?status=running"
    
    # Задачи конкретного пользователя
    curl "http://localhost:8000/api/v1/research?user_id=user123"
    
    # С пагинацией
    curl "http://localhost:8000/api/v1/research?limit=20&offset=40"
    ```
    """
    storage = get_storage()
    
    # Получаем все задачи (опционально по user_id)
    tasks = storage.list_tasks(user_id=user_id)
    
    # Фильтрация по статусу
    if status:
        tasks = [t for t in tasks if t["status"] == status]
    
    # Подсчет статистики
    stats = {
        "total": len(tasks),
        "pending": sum(1 for t in tasks if t["status"] == "pending"),
        "running": sum(1 for t in tasks if t["status"] == "running"),
        "completed": sum(1 for t in tasks if t["status"] == "completed"),
        "failed": sum(1 for t in tasks if t["status"] == "failed"),
    }
    
    # Пагинация
    paginated_tasks = tasks[offset:offset + limit]
    
    # Конвертируем в ResearchTaskStatus
    task_statuses = [
        ResearchTaskStatus(
            task_id=t["task_id"],
            status=t["status"],
            progress=t["progress"],
            current_node=t["current_node"],
            question=t["question"],
            created_at=t["created_at"],
            started_at=t["started_at"],
            completed_at=t["completed_at"],
            error=t["error"],
            total_iterations=t["total_iterations"],
            log_preview=t["log"][-10:] if t["log"] else []
        )
        for t in paginated_tasks
    ]
    
    return TaskListResponse(
        tasks=task_statuses,
        **stats
    )


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINTS: Batch Operations (параллельный запуск)
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/api/v1/research/batch", response_model=List[ResearchTaskCreated], status_code=202)
async def create_batch_research(requests: List[ResearchRequest]):
    """
    Создать множество задач одновременно (batch).
    
    Все задачи запускаются параллельно.
    
    **Пример:**
    ```bash
    curl -X POST "http://localhost:8000/api/v1/research/batch" \\
         -H "Content-Type: application/json" \\
         -d '[
           {
             "question": "Как работает авторизация?",
             "graph": "graph_simple",
             "model": "FinamMiniMax2_1"
           },
           {
             "question": "Какие есть API endpoints?",
             "graph": "graph_simple",
             "model": "FinamMiniMax2_1"
           }
         ]'
    ```
    
    **Response:**
    ```json
    [
      {
        "task_id": "a1b2c3d4...",
        "status": "pending",
        "status_url": "...",
        "result_url": "..."
      },
      {
        "task_id": "e5f6g7h8...",
        "status": "pending",
        "status_url": "...",
        "result_url": "..."
      }
    ]
    ```
    """
    if not requests:
        raise HTTPException(status_code=400, detail="Request list is empty")
    
    if len(requests) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 tasks per batch request"
        )
    
    storage = get_storage()
    created_tasks = []
    
    for request in requests:
        # Генерируем ID
        task_id = str(uuid.uuid4())
        
        # Параметры
        params = {
            "graph": request.graph,
            "model": request.model,
            "openrouter_model": request.openrouter_model,
            "openrouter_api_key": request.openrouter_api_key,
            "tools": request.tools,
            "max_queries_per_task": request.max_queries_per_task,
            "max_iterations_per_task": request.max_iterations_per_task,
            "enable_phoenix": request.enable_phoenix,
            "user_id": request.user_id,
            "priority": request.priority,
        }
        
        # Создаем задачу
        storage.create_task(task_id, request.question, params)
        
        # Запускаем в background
        submit_task(task_id, request.question, params)
        
        created_tasks.append(
            ResearchTaskCreated(
                task_id=task_id,
                status="pending",
                message="Task created successfully",
                status_url=f"/api/v1/research/{task_id}/status",
                result_url=f"/api/v1/research/{task_id}/result"
            )
        )
    
    return created_tasks


# ═══════════════════════════════════════════════════════════════════════════
# STARTUP / SHUTDOWN
# ═══════════════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup_event():
    """Инициализация при старте."""
    global _PHOENIX_URL
    
    print("=" * 70)
    print("🚀 FINAM Deep Research API")
    print("=" * 70)
    
    # 🔥 ИНИЦИАЛИЗИРУЕМ PHOENIX ОДИН РАЗ ПРИ СТАРТЕ
    from ..tracing import setup_phoenix
    _PHOENIX_URL = setup_phoenix()
    
    if _PHOENIX_URL:
        print(f"🔭 Phoenix tracing: {_PHOENIX_URL}")
    else:
        print("⚠️  Phoenix tracing: disabled")
    
    print(f"📋 Docs: http://localhost:8000/docs")
    print(f"📊 Health: http://localhost:8000/health")
    print(f"🔧 Max parallel tasks: 10")
    print("=" * 70)


@app.on_event("shutdown")
async def shutdown_event():
    """Очистка при остановке."""
    from .executor import shutdown
    print("\n🛑 Shutting down executor...")
    shutdown(wait=True)
    print("✅ Shutdown complete")
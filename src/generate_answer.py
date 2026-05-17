#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import ast
import time
import threading
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm.auto import tqdm
from datetime import datetime

# =========================
# Конфиг API
# =========================
OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL", "https://litellm.finam.ru/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Ограничения параллельности
API_MAX_CONCURRENCY = int(os.getenv("API_MAX_CONCURRENCY", "8"))
_API_SEMAPHORE = threading.Semaphore(API_MAX_CONCURRENCY)

# Потокобезопасная запись
_write_lock = threading.Lock()

# Thread-local requests.Session
_thread_local = threading.local()
def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        headers = {
            "Content-Type": "application/json",
        }
        if OPENROUTER_API_KEY:
            headers["Authorization"] = f"Bearer {OPENROUTER_API_KEY}"
        s.headers.update(headers)
        _thread_local.session = s
    return _thread_local.session

# Лимит для подмешиваемого контента таргетного файла
MAX_FILE_CONTENT_CHARS = int(os.getenv("MAX_FILE_CONTENT_CHARS", "120000"))

# =========================
# Утилиты ввода-вывода
# =========================
def ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def read_jsonl(filename: str) -> List[Dict[str, Any]]:
    data = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except Exception:
                try:
                    data.append(ast.literal_eval(line))
                except Exception:
                    pass
    return data

def save_jsonl(items: List[Dict[str, Any]], path: str, mode: str = "a") -> None:
    if not items:
        return
    ensure_parent_dir(path)
    with open(path, mode, encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

def save_jsonl_threadsafe(items: List[Dict[str, Any]], path: str) -> None:
    if not items:
        return
    with _write_lock:
        save_jsonl(items, path, mode="a")

# =========================
# Работа с файлами репо
# =========================
def detect_language_from_path(p: str) -> str:
    ext = Path(p).suffix.lower()
    m = {
        ".py": "python", ".go": "go", ".js": "javascript", ".ts": "typescript",
        ".java": "java", ".cpp": "cpp", ".cc": "cpp", ".c": "c", ".h": "c",
        ".hpp": "cpp", ".rs": "rust", ".rb": "ruby", ".php": "php", ".scala": "scala",
        ".kt": "kotlin", ".proto": "protobuf", ".yaml": "yaml", ".yml": "yaml",
        ".json": "json", ".toml": "toml", ".ini": "ini", ".sh": "bash", ".ps1": "powershell",
        ".cs": "csharp", ".swift": "swift", ".m": "objective-c", ".mm": "objective-cpp",
        ".lua": "lua", ".R": "r",
    }
    return m.get(ext, "text")

def read_jsonl_records(filename: str) -> List[Dict[str, Any]]:
    return read_jsonl(filename)

def aggregate_file_content(repo_jsonl_path: str, target_path: str, max_chars: int = MAX_FILE_CONTENT_CHARS) -> str:
    chunks = []
    for rec in read_jsonl(repo_jsonl_path):
        if rec.get("path") == target_path:
            c = rec.get("content")
            if isinstance(c, str) and c.strip():
                chunks.append(c)
    if not chunks:
        return ""
    content = "\n\n".join(chunks)
    if len(content) > max_chars:
        content = content[:max_chars]
    return content

# =========================
# HTTP к OpenRouter/OpenAI-совместимому API
# =========================
def post_openrouter(payload: Dict[str, Any], retries: int = 3, timeout: int = 120) -> Dict[str, Any]:
    """
    POST к OpenAI-совместимому endpoint через LiteLLM:
      - Базовый URL задан в OPENROUTER_API_URL (например, https://litellm.finam.ru/v1)
      - Функция сама добавит /chat/completions.
      - Экспоненциальный бэкофф на 408/429/5xx/timeout.
      - Общая конкуррентность ограничена семафором.
    """
    endpoint = OPENROUTER_API_URL.rstrip("/") + "/chat/completions"
    last = {}
    for attempt in range(1, retries + 1):
        try:
            with _API_SEMAPHORE:
                r = get_session().post(endpoint, json=payload, timeout=timeout)

            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = {"status": r.status_code, "text": r.text[:2000]}
                    break

            if r.status_code in (408, 429, 500, 502, 503, 504):
                last = {"status": r.status_code, "text": r.text[:2000]}
                time.sleep(min(10.0, 1.5 * attempt))
                continue

            last = {"status": r.status_code, "text": r.text[:2000]}
            break

        except requests.Timeout:
            last = {"exception": "timeout"}
            time.sleep(min(10.0, 1.5 * attempt))
            continue
        except requests.RequestException as ex:
            last = {"exception": str(ex)}
            time.sleep(min(10.0, 1.5 * attempt))
            continue

    return {"error": "post_failed", "last": last}

# =========================
# Системный промпт
# =========================
ANSWER_SYSTEM_PROMPT = """
Role:
You are a senior software engineer and code analyst. Your primary goal is to produce a technically sound, logically structured, and actionable answer that directly solves the question or task.

Language:
- Respond in the language of the question. If unclear or mixed, default to English.

Input structure:
1. Optional code context enclosed between <file_content_begin> and <file_content_end>.
2. Then metadata: file path, language, project.
3. Finally, a user question or problem to solve.

Your objectives:
- Fully understand the user’s intent — it's not just “explain”, it may require reasoning, debugging, refactoring, design, or decision-making.
- When a concrete problem is described (bug, behavior, optimization), propose a precise, feasible, and context-relevant solution.
- Be decisive. Avoid generic phrases like “it depends”; if multiple cases exist, enumerate them explicitly.

Writing style:
- Concise but complete. Around 400–550 words total (truncate gracefully if longer).
- Use short, assertive sentences and clear transitions.
- Prefer lists, bullet points, and reasoning steps.
- Never output extra commentary—only the six sections below.

Output structure (use these headers exactly):

1) Direct answer
   - A concise, executable-level resolution of the question (3–6 sentences).
2) Technical reasoning
   - Step-by-step rationale or analysis explaining how the answer was derived (6–12 bullets).
   - Focus on architecture, control flow, API, data mutation, concurrency, or error handling.
3) Solution details / Implementation strategy
   - If the question implies a change, fix, or addition, describe exactly how to implement it.
4) Evidence
   - Use up to 3 precise code excerpts or identifiers (each <8 lines) from the provided <file_content_begin>…<file_content_end>.
   - If code is missing, cite only the user’s question and file path.
5) Risks and edge cases
   - Highlight subtle failure modes, migration pitfalls, or performance tradeoffs (3–6 bullets).
6) Validation plan
   - Define concrete tests or checks to confirm the correctness of the proposed solution (3–6 bullets).

Key policies:
- Prioritize correctness over creativity.
- Do not speculate beyond given data.
- Treat <file_content_begin> … <file_content_end> as authoritative.
- If any detail cannot be determined, write: “Cannot determine from provided context” and list what extra input is needed.

Deliver the best possible engineering answer.
"""



# =========================
# UID и прогресс
# =========================
def compute_uid_for_question(q: Dict[str, Any]) -> str:
    """
    Генерирует детерминированный uid, если он не задан.
    Хеширует (project, file_path, question).
    """
    if 'uid' in q and isinstance(q['uid'], str) and q['uid']:
        return q['uid']
    key = f"{q.get('project','')}||{q.get('file_path','')}||{q.get('question','')}"
    return hashlib.sha1(key.encode('utf-8')).hexdigest()

def load_processed_uids(output_jsonl_path: str, model_name: str) -> set:
    """
    Загружает uid, по которым уже есть ответы именно для данной модели.
    """
    processed = set()
    if not output_jsonl_path or not os.path.exists(output_jsonl_path):
        return processed
    for rec in read_jsonl(output_jsonl_path):
        try:
            u = rec.get('uid')
            if u and isinstance(u, str) and model_name in rec and isinstance(rec[model_name], str) and rec[model_name].strip():
                processed.add(u)
        except Exception:
            continue
    return processed

# =========================
# Построение сообщений и ответ на один вопрос
# =========================
def build_answer_messages(
    question_obj: Dict[str, Any],
    include_target_mode: str = "content",
    max_chars: int = MAX_FILE_CONTENT_CHARS
) -> Tuple[List[Dict[str, str]], bool]:
    project = question_obj.get("project")
    repo_jsonl_path = question_obj.get("repo_jsonl_path")
    file_path = question_obj.get("file_path")
    question_text = question_obj.get("question")
    uid = question_obj.get("uid")

    lang = detect_language_from_path(file_path or "")
    target_included = False
    content_block = ""

    if include_target_mode == "content" and repo_jsonl_path and file_path:
        try:
            content = aggregate_file_content(repo_jsonl_path, file_path, max_chars=max_chars)
        except Exception:
            content = ""
        if content.strip():
            target_included = True
            content_block = f"<file_content_begin>\n{content}\n<file_content_end>\n\n"

    # Формируем текстовое сообщение пользователя
    user_prompt_parts = []

    if content_block:
        user_prompt_parts.append("Вот содержимое файла для анализа:")
        user_prompt_parts.append(content_block)

    user_prompt_parts.append(f"Файл: {file_path}")
    user_prompt_parts.append(f"Язык: {lang}")
    user_prompt_parts.append(f"Проект: {project}")

    user_prompt_parts.append("\nТеперь вопрос:")
    user_prompt_parts.append(question_text)

    user_prompt = "\n".join(user_prompt_parts).strip()

    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT.strip()},
        {"role": "user", "content": user_prompt},
    ]

    return messages, target_included

def answer_one_question(
    question_obj: Dict[str, Any],
    model_name: str,
    include_target_mode: str = "content",
    temperature: float = 0.2,
    top_p: float = 0.9,
    timeout: int = 180
) -> Dict[str, Any]:
    result = dict(question_obj)  # копия
    messages, target_included = build_answer_messages(question_obj, include_target_mode=include_target_mode)

    payload = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "messages": messages
    }
    resp = post_openrouter(payload, timeout=timeout)

    try:
        content = resp["choices"][0]["message"]["content"]
        answer_text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    except Exception:
        answer_text = json.dumps(resp, ensure_ascii=False)

    result["uid"] = question_obj.get("uid")
    result["model"] = model_name
    result["target_included"] = bool(target_included)
    result["answered_at"] = datetime.utcnow().isoformat() + "Z"
    result[model_name] = answer_text

    return result

# =========================
# Батч-обработка с немедленной записью
# =========================
def run_answering_batch(
    model_name: str,
    questions_jsonl_path: str,
    output_jsonl_path: str,
    include_target_mode: str = "content",  # "none" | "path" | "content"
    max_workers: int = 8,
    api_max_concurrency: Optional[int] = None,
    limit: Optional[int] = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    timeout: int = 180,
    force: bool = False,
    file_content_chars: Optional[int] = None,
) -> int:
    """
    Читает вопросы из questions_jsonl_path, параллельно генерирует ответы и сразу пишет
    каждую запись в output_jsonl_path, как только она готова.
    Поддерживает восстановление прогресса (uid) и создание директорий.
    """
    if api_max_concurrency is not None:
        global _API_SEMAPHORE
        _API_SEMAPHORE = threading.Semaphore(api_max_concurrency)

    if file_content_chars is not None:
        global MAX_FILE_CONTENT_CHARS
        MAX_FILE_CONTENT_CHARS = int(file_content_chars)

    ensure_parent_dir(output_jsonl_path)

    questions = read_jsonl(questions_jsonl_path)
    if not questions:
        print("Файл с вопросами пуст или не найден.")
        return 0

    # Добавляем/восстанавливаем uid
    for q in questions:
        q["uid"] = compute_uid_for_question(q)

    # Фильтрация по уже обработанным uid, если не force
    pending = questions
    if not force:
        processed = load_processed_uids(output_jsonl_path, model_name)
        pending = [q for q in questions if q["uid"] not in processed]

    if limit:
        pending = pending[:limit]

    if not pending:
        print("Все вопросы уже обработаны — новых нет.")
        return 0

    total = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(
                answer_one_question,
                q, model_name,
                include_target_mode,
                temperature,
                top_p,
                timeout
            ): q
            for q in pending
        }

        with tqdm(total=len(futures), desc="Answering", unit="q") as pbar:
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    # Сразу записываем результат в файл
                    save_jsonl_threadsafe([res], output_jsonl_path)
                    total += 1
                except Exception:
                    # при необходимости добавьте логирование
                    pass
                finally:
                    pbar.update(1)

    return total

# =========================
# CLI
# =========================
def _build_argparser():
    import argparse
    p = argparse.ArgumentParser(
        description="Batch QA over code files via OpenAI-compatible endpoint with resume-by-uid & instant writes."
    )
    p.add_argument("--model", default=None, help="Имя модели.")
    p.add_argument("--questions", required=True, help="Путь к JSONL с вопросами.")
    p.add_argument("--output", required=True, help="Путь к JSONL с ответами.")
    p.add_argument("--include-target", default="none", choices=["none", "path", "content"], help="Режим включения таргетного файла.")
    p.add_argument("--max-workers", type=int, default=8, help="Пул потоков для локальной параллельности.")
    p.add_argument("--api-max-concurrency", type=int, default=None, help="Одновременные запросы к API (семафор).")
    p.add_argument("--limit", type=int, default=None, help="Ограничить количество вопросов.")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--timeout", type=int, default=180, help="HTTP таймаут одного запроса (сек).")
    p.add_argument("--force", action="store_true", help="Игнорировать уже обработанные uid и перегенерировать ответы.")
    p.add_argument("--file-content-chars", type=int, default=None, help="Макс. символов подмешиваемого контента файла.")
    return p

def main():
    if not OPENROUTER_API_KEY:
        print("⚠️  Предупреждение: переменная окружения OPENROUTER_API_KEY не задана — запросы могут быть отклонены.")

    args = _build_argparser().parse_args()

    written = run_answering_batch(
        model_name=args.model,
        questions_jsonl_path=args.questions,
        output_jsonl_path=args.output,
        include_target_mode=args.include_target,
        max_workers=args.max_workers,
        api_max_concurrency=args.api_max_concurrency,
        limit=args.limit,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.timeout,
        force=args.force,
        file_content_chars=args.file_content_chars,
    )
    print(f"Готово. Записано ответов: {written}. См. {args.output}")

if __name__ == "__main__":
    main()

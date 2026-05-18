# utils/search_results.py

"""
Парсинг и нормализация результатов HFLocalSearchTool.
"""

import json
from typing import Any, Dict, List


def _safe_score(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def parse_hf_local_search_output(
    raw: str,
    max_snippet_chars: int,
    max_docs: int = 2,
) -> List[Dict[str, Any]]:
    """
    Парсит JSONL ответ HFLocalSearchTool.
    Невалидные строки пропускаются.
    Слишком большие snippet_text отбрасываются полностью.
    """
    if not raw:
        return []

    parsed_docs: List[Dict[str, Any]] = []

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not isinstance(obj, dict):
            continue

        snippet_text = obj.get("snippet_text")
        if not isinstance(snippet_text, str):
            continue

        snippet_text = snippet_text.strip()
        if not snippet_text:
            continue

        # oversized документы полностью дропаем
        if len(snippet_text) > max_snippet_chars:
            continue

        doc = {
            "_score": _safe_score(obj.get("_score")),
            "file_extension": str(obj.get("file_extension") or ""),
            "file_path": str(obj.get("file_path") or ""),
            "project_name": str(obj.get("project_name") or ""),
            "repo_path": str(obj.get("repo_path") or ""),
            "snippet_text": snippet_text,
        }
        parsed_docs.append(doc)

    # дедупликация
    unique_docs: List[Dict[str, Any]] = []
    seen = set()

    for doc in sorted(parsed_docs, key=lambda x: x["_score"], reverse=True):
        key = (doc["file_path"], doc["snippet_text"])
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)

        if len(unique_docs) >= max_docs:
            break

    return unique_docs


def build_source_refs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Строит компактные source refs для storage/context.
    """
    refs: List[Dict[str, Any]] = []
    seen = set()

    for doc in docs:
        label = " | ".join(
            part for part in [
                doc.get("project_name", ""),
                doc.get("repo_path", ""),
                doc.get("file_path", ""),
            ] if part
        ) or "(unknown source)"

        if label in seen:
            continue
        seen.add(label)

        refs.append({
            "label": label,
            "project_name": doc.get("project_name", ""),
            "repo_path": doc.get("repo_path", ""),
            "file_path": doc.get("file_path", ""),
            "score": doc.get("_score", 0.0),
        })

    return refs


def render_docs_for_prompt(docs: List[Dict[str, Any]]) -> str:
    """
    Рендерит документы в компактный текст для summarize_sources.
    """
    blocks: List[str] = []

    for idx, doc in enumerate(docs, 1):
        blocks.append(
            f"[DOCUMENT {idx}]\n"
            f"project_name: {doc.get('project_name', '')}\n"
            f"repo_path: {doc.get('repo_path', '')}\n"
            f"file_path: {doc.get('file_path', '')}\n"
            f"score: {doc.get('_score', 0.0)}\n"
            f"snippet_text:\n{doc.get('snippet_text', '')}\n"
        )

    return "\n".join(blocks)

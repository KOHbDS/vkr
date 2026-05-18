#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import time
import argparse
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm.auto import tqdm

# =========================
# Defaults
# =========================

DEFAULT_API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-5")
DEFAULT_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
DEFAULT_RETRIES = int(os.getenv("REQUEST_RETRIES", "3"))

DEFAULT_MAX_FILE_CONTEXT_CHARS = int(os.getenv("MAX_FILE_CONTEXT_CHARS", "20000"))
DEFAULT_INCLUDE_FILE_CONTEXT = os.getenv("INCLUDE_FILE_CONTEXT", "false").lower() == "true"
DEFAULT_INCLUDE_RELEVANT_CONTEXT = os.getenv("INCLUDE_RELEVANT_CONTEXT", "true").lower() == "true"

DEFAULT_FILE_PATH_FIELD = os.getenv("FILE_PATH_FIELD", "file_path")
DEFAULT_REPO_JSONL_FIELD = os.getenv("REPO_JSONL_FIELD", "repo_jsonl_path")
DEFAULT_QUESTION_FIELD = os.getenv("QUESTION_FIELD", "question")
DEFAULT_RELEVANT_CONTEXT_FIELD = os.getenv("RELEVANT_CONTEXT_FIELD", "judge_relevant_file_context")
DEFAULT_RELEVANT_BLOCK_IDS_FIELD = os.getenv("RELEVANT_BLOCK_IDS_FIELD", "judge_relevant_block_ids")
DEFAULT_RELEVANT_BLOCK_REASONS_FIELD = os.getenv("RELEVANT_BLOCK_REASONS_FIELD", "judge_relevant_block_reasons")
DEFAULT_RELEVANT_COVERAGE_NOTE_FIELD = os.getenv("RELEVANT_COVERAGE_NOTE_FIELD", "judge_relevant_coverage_note")
DEFAULT_CONTEXT_STATUS_FIELD = os.getenv("CONTEXT_STATUS_FIELD", "judge_context_status")

_write_lock = threading.Lock()
_file_context_lock = threading.Lock()

_session = requests.Session()
_file_context_cache: Dict[tuple, str] = {}

JUDGE_SYSTEM_PROMPT = """
You are an impartial senior software engineer. Compare two answers (A and B) to the SAME engineering question.

You may be given:
- the original engineering question
- the target file path
- target file context
- relevant file-grounded context extracted from the target file
- optional search snippets

Primary goal:
Pick the answer that is most useful AND most correct for an engineer, grounded in the provided code context when available.

Priority:
1) Grounded correctness with respect to the provided relevant file context or target file context.
2) Task coverage and usefulness for the user (completeness, concrete steps, actionable guidance).
3) Technical correctness (no wrong claims).
4) Clarity and focus (concise, structured; no fluff).
5) Safety/compliance.

Rules:
- If relevant file-grounded context is provided, treat it as the main source of truth.
- If full target file context is provided, use it as source of truth.
- Penalize claims that contradict the provided code context.
- Penalize invented details not supported by the provided code context.
- Do NOT reward verbosity; prefer precise, grounded, actionable content.
- If one answer is more cautious because the provided context is insufficient, that may be better than unsupported specificity.
- If both are strong, prefer the one with better grounded coverage.
- If both are flawed or similarly good, choose "tie".
- Ignore model identity and formatting flair.
- Conflicts with provided file context or relevant context are disqualifying errors.

Output ONLY a single JSON object with this schema:
{
  "winner": "A" | "B" | "tie",
  "justification": "≤80 words comparing A vs B using the criteria; cite provided context if relevant",
  "issues": {
    "A": ["hallucination"|"incorrect"|"missing-parts"|"unclear"|"unsafe"|"weak-evidence"],
    "B": ["hallucination"|"incorrect"|"missing-parts"|"unclear"|"unsafe"|"weak-evidence"]
  }
}
"""

# =========================
# IO
# =========================

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    if not path or not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return data


def append_jsonl(item: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_by_uid(path: str) -> Dict[str, Dict[str, Any]]:
    return {row.get("uid"): row for row in read_jsonl(path) if row.get("uid")}


def safe_extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass

    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    try:
        return json.loads(cleaned)
    except Exception:
        return {}

# =========================
# Validation coverage checks
# =========================

def ensure_parent_and_touch(path: str, truncate: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "w" if truncate else "a"
    with open(path, mode, encoding="utf-8"):
        pass


def extract_answer_uids(rows: List[Dict[str, Any]], answer_field: str) -> Set[str]:
    """
    UID считается 'отвеченным', если:
    - uid есть
    - поле answer_field есть
    - это непустая строка
    """
    answered = set()
    for row in rows:
        uid = row.get("uid")
        if not uid:
            continue
        val = row.get(answer_field)
        if isinstance(val, str) and val.strip():
            answered.add(uid)
    return answered


def extract_question_uids(rows: List[Dict[str, Any]]) -> Set[str]:
    return {row.get("uid") for row in rows if row.get("uid")}


def describe_uid_diff(expected: Set[str], actual: Set[str], label: str) -> Dict[str, Any]:
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    return {
        "label": label,
        "expected_count": len(expected),
        "actual_count": len(actual),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_sample": missing[:10],
        "extra_sample": extra[:10],
    }


def check_answer_coverage_against_questions(
    q_rows: List[Dict[str, Any]],
    a_rows: List[Dict[str, Any]],
    b_rows: List[Dict[str, Any]],
    field_a: str,
    field_b: str,
) -> Dict[str, Any]:
    """
    Требуем строгого совпадения по uid с questions:
    - число answered uid должно совпадать
    - множество answered uid должно совпадать
    """
    question_uids = extract_question_uids(q_rows)
    a_answered_uids = extract_answer_uids(a_rows, field_a)
    b_answered_uids = extract_answer_uids(b_rows, field_b)

    a_ok = (a_answered_uids == question_uids)
    b_ok = (b_answered_uids == question_uids)

    return {
        "ok": a_ok and b_ok,
        "questions_count": len(question_uids),
        "a": describe_uid_diff(question_uids, a_answered_uids, "A"),
        "b": describe_uid_diff(question_uids, b_answered_uids, "B"),
    }

# =========================
# File context fallback loading
# =========================

def _pick_text_field(obj: Dict[str, Any]) -> str:
    candidates = [
        "snippet_text",
        "content",
        "text",
        "code",
        "body",
    ]
    for key in candidates:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _pick_file_path(obj: Dict[str, Any]) -> str:
    for key in ["file_path", "path", "filepath"]:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def load_target_file_context(
    repo_jsonl_path: str,
    file_path: str,
    max_chars: int = DEFAULT_MAX_FILE_CONTEXT_CHARS,
) -> str:
    """
    Fallback: загружает полный/почти полный контекст target file из repo_jsonl_path.
    Используется, если judge_relevant_file_context отсутствует, но включен include-file-context.
    """
    if not repo_jsonl_path or not file_path:
        return ""

    cache_key = (repo_jsonl_path, file_path, max_chars)
    with _file_context_lock:
        if cache_key in _file_context_cache:
            return _file_context_cache[cache_key]

    if not os.path.exists(repo_jsonl_path):
        return ""

    matched_blocks: List[str] = []

    try:
        with open(repo_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                obj_file_path = _pick_file_path(obj)
                if obj_file_path != file_path:
                    continue

                text = _pick_text_field(obj)
                if text:
                    matched_blocks.append(text)
    except Exception:
        return ""

    if not matched_blocks:
        return ""

    deduped = []
    seen = set()
    for block in matched_blocks:
        b = block.strip()
        if not b or b in seen:
            continue
        seen.add(b)
        deduped.append(b)

    labeled = []
    for i, block in enumerate(deduped, 1):
        labeled.append(f"[FILE_BLOCK {i}]\n{block}")

    merged = "\n\n".join(labeled)
    if len(merged) > max_chars:
        merged = merged[:max_chars] + "\n\n[TRUNCATED]"

    with _file_context_lock:
        _file_context_cache[cache_key] = merged

    return merged

# =========================
# HTTP
# =========================

def make_headers(api_key: Optional[str]) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}" if api_key else "",
        "Content-Type": "application/json",
    }


def post_openrouter(
    payload: Dict[str, Any],
    api_url: str,
    api_key: Optional[str],
    retries: int = DEFAULT_RETRIES,
    timeout: int = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    headers = make_headers(api_key)
    last = {}

    for attempt in range(1, retries + 1):
        try:
            r = _session.post(api_url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = {"status": r.status_code, "text": r.text[:3000]}
        except requests.RequestException as ex:
            last = {"exception": str(ex)}

        time.sleep(min(10.0, 0.8 * attempt))

    return {"error": "post_failed", "last": last}

# =========================
# Judge payload
# =========================

def build_user_text(
    question: str,
    ans_a: str,
    ans_b: str,
    snippets: str = "",
    include_snippets: bool = False,
    file_path: str = "",
    repo_jsonl_path: str = "",
    relevant_context: str = "",
    relevant_block_ids: Optional[List[Any]] = None,
    relevant_block_reasons: Optional[List[Dict[str, Any]]] = None,
    relevant_coverage_note: str = "",
    full_file_context: str = "",
) -> str:
    header_block = ""
    if file_path:
        header_block += f"TARGET_FILE_PATH:\n{file_path}\n\n"
    if repo_jsonl_path:
        header_block += f"TARGET_REPO_JSONL_PATH:\n{repo_jsonl_path}\n\n"

    relevant_block = ""
    if relevant_context and relevant_context.strip():
        relevant_block += f"RELEVANT_FILE_CONTEXT:\n{relevant_context}\n\n"

        if relevant_block_ids:
            relevant_block += f"RELEVANT_BLOCK_IDS:\n{json.dumps(relevant_block_ids, ensure_ascii=False)}\n\n"

        if relevant_block_reasons:
            relevant_block += (
                "RELEVANT_BLOCK_REASONS:\n"
                f"{json.dumps(relevant_block_reasons, ensure_ascii=False, indent=2)}\n\n"
            )

        if relevant_coverage_note and relevant_coverage_note.strip():
            relevant_block += f"RELEVANT_CONTEXT_COVERAGE_NOTE:\n{relevant_coverage_note}\n\n"

    file_block = ""
    if full_file_context and full_file_context.strip():
        file_block = f"FULL_TARGET_FILE_CONTEXT:\n{full_file_context}\n\n"

    snippets_block = ""
    if include_snippets and snippets and snippets.strip():
        snippets_block = f"SEARCH_RESULTS (optional):\n{snippets}\n\n"

    return (
        f"Question:\n{question}\n\n"
        f"{header_block}"
        f"{relevant_block}"
        f"{file_block}"
        f"{snippets_block}"
        f"Answer A:\n{ans_a}\n\n"
        f"Answer B:\n{ans_b}\n"
    )


def judge_compare(
    question: str,
    answer_a: str,
    answer_b: str,
    api_url: str,
    api_key: Optional[str],
    judge_model: str,
    snippets: str = "",
    include_snippets: bool = False,
    file_path: str = "",
    repo_jsonl_path: str = "",
    relevant_context: str = "",
    relevant_block_ids: Optional[List[Any]] = None,
    relevant_block_reasons: Optional[List[Dict[str, Any]]] = None,
    relevant_coverage_note: str = "",
    full_file_context: str = "",
    retries: int = DEFAULT_RETRIES,
    timeout: int = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    user_text = build_user_text(
        question=question,
        ans_a=answer_a,
        ans_b=answer_b,
        snippets=snippets,
        include_snippets=include_snippets,
        file_path=file_path,
        repo_jsonl_path=repo_jsonl_path,
        relevant_context=relevant_context,
        relevant_block_ids=relevant_block_ids,
        relevant_block_reasons=relevant_block_reasons,
        relevant_coverage_note=relevant_coverage_note,
        full_file_context=full_file_context,
    )

    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_text}
        ]
    }

    resp = post_openrouter(
        payload,
        api_url=api_url,
        api_key=api_key,
        retries=retries,
        timeout=timeout,
    )

    try:
        content = resp["choices"][0]["message"]["content"]
    except Exception:
        print(resp)
        return {}

    return safe_extract_json(content)

# =========================
# Core logic
# =========================

def select_question_for_uid(
    uid: str,
    a_row: Optional[Dict[str, Any]],
    b_row: Optional[Dict[str, Any]],
    q_map: Optional[Dict[str, Dict[str, Any]]],
    question_field: str,
) -> str:
    if q_map and uid in q_map:
        q = q_map[uid].get(question_field)
        if isinstance(q, str) and q.strip():
            return q

    if a_row:
        q = a_row.get(question_field)
        if isinstance(q, str) and q.strip():
            return q

    if b_row:
        q = b_row.get(question_field)
        if isinstance(q, str) and q.strip():
            return q

    return ""


def select_meta_for_uid(
    uid: str,
    a_row: Optional[Dict[str, Any]],
    b_row: Optional[Dict[str, Any]],
    q_map: Optional[Dict[str, Dict[str, Any]]],
    file_path_field: str,
    repo_jsonl_field: str,
    relevant_context_field: str,
    relevant_block_ids_field: str,
    relevant_block_reasons_field: str,
    relevant_coverage_note_field: str,
    context_status_field: str,
) -> Dict[str, Any]:
    sources = []
    if q_map and uid in q_map:
        sources.append(q_map[uid])
    if a_row:
        sources.append(a_row)
    if b_row:
        sources.append(b_row)

    out = {
        "file_path": "",
        "repo_jsonl_path": "",
        "relevant_context": "",
        "relevant_block_ids": [],
        "relevant_block_reasons": [],
        "relevant_coverage_note": "",
        "context_status": "",
    }

    for src in sources:
        if not out["file_path"]:
            fp = src.get(file_path_field)
            if isinstance(fp, str) and fp.strip():
                out["file_path"] = fp

        if not out["repo_jsonl_path"]:
            rp = src.get(repo_jsonl_field)
            if isinstance(rp, str) and rp.strip():
                out["repo_jsonl_path"] = rp

        if not out["relevant_context"]:
            rc = src.get(relevant_context_field)
            if isinstance(rc, str) and rc.strip():
                out["relevant_context"] = rc

        if not out["relevant_block_ids"]:
            ids = src.get(relevant_block_ids_field)
            if isinstance(ids, list):
                out["relevant_block_ids"] = ids

        if not out["relevant_block_reasons"]:
            reasons = src.get(relevant_block_reasons_field)
            if isinstance(reasons, list):
                out["relevant_block_reasons"] = reasons

        if not out["relevant_coverage_note"]:
            note = src.get(relevant_coverage_note_field)
            if isinstance(note, str) and note.strip():
                out["relevant_coverage_note"] = note

        if not out["context_status"]:
            status = src.get(context_status_field)
            if isinstance(status, str) and status.strip():
                out["context_status"] = status

    return out


def derive_scores(winner: str, nameA: str, nameB: str) -> Dict[str, float]:
    if winner == "A":
        return {nameA: 1.0, nameB: 0.0}
    if winner == "B":
        return {nameA: 0.0, nameB: 1.0}
    return {nameA: 0.5, nameB: 0.5}


def compare_one(
    uid: str,
    a_row: Dict[str, Any],
    b_row: Dict[str, Any],
    field_a: str,
    field_b: str,
    order: str,  # "normal" -> A vs B; "inverted" -> B vs A
    api_url: str,
    api_key: Optional[str],
    judge_model: str,
    q_map: Optional[Dict[str, Dict[str, Any]]],
    question_field: str,
    include_snippets: bool,
    snippets_field: Optional[str],
    model_a_name: str,
    model_b_name: str,
    include_relevant_context: bool,
    relevant_context_field: str,
    relevant_block_ids_field: str,
    relevant_block_reasons_field: str,
    relevant_coverage_note_field: str,
    context_status_field: str,
    include_file_context: bool,
    file_path_field: str,
    repo_jsonl_field: str,
    max_file_context_chars: int,
    retries: int,
    timeout: int,
) -> Dict[str, Any]:
    question = select_question_for_uid(uid, a_row, b_row, q_map, question_field)
    if not question:
        return {}

    text_a = a_row.get(field_a, "")
    text_b = b_row.get(field_b, "")
    if not isinstance(text_a, str) or not text_a.strip():
        return {}
    if not isinstance(text_b, str) or not text_b.strip():
        return {}

    snippets = ""
    if include_snippets and q_map and uid in q_map and snippets_field:
        s = q_map[uid].get(snippets_field)
        if isinstance(s, str):
            snippets = s

    meta = select_meta_for_uid(
        uid=uid,
        a_row=a_row,
        b_row=b_row,
        q_map=q_map,
        file_path_field=file_path_field,
        repo_jsonl_field=repo_jsonl_field,
        relevant_context_field=relevant_context_field,
        relevant_block_ids_field=relevant_block_ids_field,
        relevant_block_reasons_field=relevant_block_reasons_field,
        relevant_coverage_note_field=relevant_coverage_note_field,
        context_status_field=context_status_field,
    )

    file_path = meta.get("file_path", "")
    repo_jsonl_path = meta.get("repo_jsonl_path", "")

    relevant_context = ""
    relevant_block_ids = []
    relevant_block_reasons = []
    relevant_coverage_note = ""
    context_status = meta.get("context_status", "")

    if include_relevant_context:
        relevant_context = meta.get("relevant_context", "") or ""
        relevant_block_ids = meta.get("relevant_block_ids", []) or []
        relevant_block_reasons = meta.get("relevant_block_reasons", []) or []
        relevant_coverage_note = meta.get("relevant_coverage_note", "") or ""

    full_file_context = ""
    if include_file_context and not relevant_context and file_path and repo_jsonl_path:
        full_file_context = load_target_file_context(
            repo_jsonl_path=repo_jsonl_path,
            file_path=file_path,
            max_chars=max_file_context_chars,
        )

    if order == "normal":
        ansA, ansB = text_a, text_b
        fieldA, fieldB = field_a, field_b
        nameA, nameB = model_a_name, model_b_name
    else:
        ansA, ansB = text_b, text_a
        fieldA, fieldB = field_b, field_a
        nameA, nameB = model_b_name, model_a_name

    verdict = judge_compare(
        question=question,
        answer_a=ansA,
        answer_b=ansB,
        api_url=api_url,
        api_key=api_key,
        judge_model=judge_model,
        snippets=snippets,
        include_snippets=include_snippets,
        file_path=file_path,
        repo_jsonl_path=repo_jsonl_path,
        relevant_context=relevant_context,
        relevant_block_ids=relevant_block_ids,
        relevant_block_reasons=relevant_block_reasons,
        relevant_coverage_note=relevant_coverage_note,
        full_file_context=full_file_context,
        retries=retries,
        timeout=timeout,
    )

    winner = verdict.get("winner")
    scores = derive_scores(winner, nameA, nameB)
    winner_model = nameA if winner == "A" else (nameB if winner == "B" else "tie")

    return {
        "uid": uid,
        "order": order,
        "question": question,
        "target_file_path": file_path,
        "target_repo_jsonl_path": repo_jsonl_path,
        "context_status": context_status,
        "relevant_context_included": bool(relevant_context),
        "full_file_context_included": bool(full_file_context),
        "models": {"A": nameA, "B": nameB},
        "answer_field_A": fieldA,
        "answer_field_B": fieldB,
        "winner": winner,
        "winner_model": winner_model,
        "scores": scores,
        "justification": verdict.get("justification"),
        "issues": verdict.get("issues"),
        "judge_model": judge_model,
    }


def intersect_uids(
    a_rows: List[Dict[str, Any]],
    b_rows: List[Dict[str, Any]],
    field_a: str,
    field_b: str
) -> List[str]:
    a_by_uid = {r.get("uid"): r for r in a_rows if r.get("uid")}
    b_by_uid = {r.get("uid"): r for r in b_rows if r.get("uid")}
    uids = []

    for uid, a_row in a_by_uid.items():
        b_row = b_by_uid.get(uid)
        if not b_row:
            continue

        if (
            isinstance(a_row.get(field_a), str) and a_row.get(field_a).strip()
            and isinstance(b_row.get(field_b), str) and b_row.get(field_b).strip()
        ):
            uids.append(uid)

    return uids


def resume_skip_set(out_path: str) -> set:
    if not out_path or not os.path.exists(out_path):
        return set()
    return set(r.get("uid") for r in read_jsonl(out_path) if r.get("uid"))


def run_batch(
    order: str,
    uids: List[str],
    a_by_uid: Dict[str, Dict[str, Any]],
    b_by_uid: Dict[str, Dict[str, Any]],
    field_a: str,
    field_b: str,
    api_url: str,
    api_key: Optional[str],
    judge_model: str,
    q_map: Optional[Dict[str, Dict[str, Any]]],
    question_field: str,
    out_path: str,
    max_workers: int,
    include_snippets: bool,
    snippets_field: Optional[str],
    include_relevant_context: bool,
    relevant_context_field: str,
    relevant_block_ids_field: str,
    relevant_block_reasons_field: str,
    relevant_coverage_note_field: str,
    context_status_field: str,
    include_file_context: bool,
    file_path_field: str,
    repo_jsonl_field: str,
    max_file_context_chars: int,
    retries: int,
    timeout: int,
    force: bool,
    limit: Optional[int],
    model_a_name: str,
    model_b_name: str,
) -> int:
    if not force:
        skip = resume_skip_set(out_path)
        uids = [u for u in uids if u not in skip]

    if limit:
        uids = uids[:limit]

    if not uids:
        print(f"[{order}] Нечего судить — список пуст.")
        return 0

    total = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(
                compare_one,
                uid,
                a_by_uid[uid],
                b_by_uid[uid],
                field_a,
                field_b,
                order,
                api_url,
                api_key,
                judge_model,
                q_map,
                question_field,
                include_snippets,
                snippets_field,
                model_a_name,
                model_b_name,
                include_relevant_context,
                relevant_context_field,
                relevant_block_ids_field,
                relevant_block_reasons_field,
                relevant_coverage_note_field,
                context_status_field,
                include_file_context,
                file_path_field,
                repo_jsonl_field,
                max_file_context_chars,
                retries,
                timeout,
            ): uid for uid in uids
        }

        with tqdm(total=len(futures), desc=f"judging:{order}", unit="q") as pbar:
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    if res:
                        append_jsonl(res, out_path)
                        total += 1
                except Exception as e:
                    print(f"[WARN] {order} uid error: {str(e)[:300]}")
                finally:
                    pbar.update(1)

    return total


def compute_agreement(out_normal: str, out_inverted: str) -> None:
    norm = load_by_uid(out_normal)
    inv = load_by_uid(out_inverted)
    agree = 0
    total = 0
    disagreements = []

    def normalize_winner(row: Dict[str, Any]) -> str:
        w = row.get("winner")
        if row.get("order") == "normal":
            return w if w in ("A", "B") else "tie"
        else:
            if w == "A":
                return "B"
            if w == "B":
                return "A"
            return "tie"

    for uid, rn in norm.items():
        ri = inv.get(uid)
        if not ri:
            continue
        total += 1
        ln = normalize_winner(rn)
        li = normalize_winner(ri)
        if ln == li:
            agree += 1
        else:
            disagreements.append({
                "uid": uid,
                "normal": rn.get("winner"),
                "inverted": ri.get("winner"),
            })

    rate = (agree / total) if total else 0.0
    print(f"Agreement (position-invariant): {agree}/{total} = {rate:.2%}")
    if disagreements:
        print("Sample disagreements (up to 5):", disagreements[:5])

# =========================
# CLI
# =========================

def build_argparser():
    p = argparse.ArgumentParser(
        description="Validation (judging) A vs B with normal and inverted orders, using enriched questions context."
    )

    # Inputs
    p.add_argument("--answers-a", required=True, help="Путь к JSONL с ответами модели A.")
    p.add_argument("--field-a", required=True, help="Имя поля в файле A, где хранится текст ответа.")
    p.add_argument("--answers-b", required=True, help="Путь к JSONL с ответами модели B.")
    p.add_argument("--field-b", required=True, help="Имя поля в файле B, где хранится текст ответа.")

    # Optional explicit model names; else stems of file paths
    p.add_argument("--model-a-name", default=None, help="Имя/лейбл модели A (по умолчанию stem файла A).")
    p.add_argument("--model-b-name", default=None, help="Имя/лейбл модели B (по умолчанию stem файла B).")

    # Questions source
    p.add_argument("--questions", default=None, help="Путь к обогащённому JSONL с вопросами.")
    p.add_argument("--question-field", default=DEFAULT_QUESTION_FIELD, help="Имя поля с текстом вопроса.")
    p.add_argument("--include-snippets", action="store_true", help="Подмешивать сниппеты из questions jsonl.")
    p.add_argument("--snippets-field", default=None, help="Поле со сниппетами в questions jsonl.")

    # Relevant context from enriched questions
    p.add_argument("--include-relevant-context", action="store_true", help="Подмешивать judge_relevant_file_context из questions.")
    p.add_argument("--relevant-context-field", default=DEFAULT_RELEVANT_CONTEXT_FIELD, help="Поле с релевантным file context.")
    p.add_argument("--relevant-block-ids-field", default=DEFAULT_RELEVANT_BLOCK_IDS_FIELD, help="Поле с judge_relevant_block_ids.")
    p.add_argument("--relevant-block-reasons-field", default=DEFAULT_RELEVANT_BLOCK_REASONS_FIELD, help="Поле с judge_relevant_block_reasons.")
    p.add_argument("--relevant-coverage-note-field", default=DEFAULT_RELEVANT_COVERAGE_NOTE_FIELD, help="Поле с judge_relevant_coverage_note.")
    p.add_argument("--context-status-field", default=DEFAULT_CONTEXT_STATUS_FIELD, help="Поле с judge_context_status.")

    # Full file context fallback
    p.add_argument("--include-file-context", action="store_true", help="Fallback: подмешивать полный target file context, если relevant_context отсутствует.")
    p.add_argument("--file-path-field", default=DEFAULT_FILE_PATH_FIELD, help="Поле с file_path.")
    p.add_argument("--repo-jsonl-field", default=DEFAULT_REPO_JSONL_FIELD, help="Поле с repo_jsonl_path.")
    p.add_argument("--max-file-context-chars", type=int, default=DEFAULT_MAX_FILE_CONTEXT_CHARS, help="Максимальный размер полного target file context.")

    # Outputs
    p.add_argument("--out-normal", required=True, help="Куда писать результаты для A vs B (normal).")
    p.add_argument("--out-inverted", required=True, help="Куда писать результаты для B vs A (inverted).")

    # Judge / API
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Имя модели-судьи.")
    p.add_argument("--api-url", default=DEFAULT_API_URL, help="API URL (OpenAI-compatible /chat/completions).")
    p.add_argument("--api-key", default=None, help="API ключ. Если не задан — берём из OPENROUTER_API_KEY/OPENAI_API_KEY.")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP timeout.")
    p.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="HTTP retries.")

    # Run control
    p.add_argument("--max-workers", type=int, default=8, help="Параллельные потоки.")
    p.add_argument("--limit", type=int, default=None, help="Ограничить число uid.")
    p.add_argument("--force", action="store_true", help="Игнорировать уже записанные uid (не резюмировать).")

    return p


def main():
    args = build_argparser().parse_args()

    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️  Предупреждение: API ключ не задан (CLI/OPENROUTER_API_KEY/OPENAI_API_KEY) — запросы, вероятно, упадут.")

    a_rows = read_jsonl(args.answers_a)
    b_rows = read_jsonl(args.answers_b)
    q_rows = read_jsonl(args.questions) if args.questions else []
    q_map = {r.get("uid"): r for r in q_rows if r.get("uid")} if q_rows else None

    name_a = args.model_a_name or Path(args.answers_a).stem
    name_b = args.model_b_name or Path(args.answers_b).stem
    print(f"Model A label: {name_a}")
    print(f"Model B label: {name_b}")

    # =========================
    # NEW: strict completeness check
    # =========================
    if q_rows:
        coverage = check_answer_coverage_against_questions(
            q_rows=q_rows,
            a_rows=a_rows,
            b_rows=b_rows,
            field_a=args.field_a,
            field_b=args.field_b,
        )

        if not coverage["ok"]:
            print("\n[SKIP VALIDATION] Answer coverage does not match questions set.")
            print(json.dumps(coverage, ensure_ascii=False, indent=2))

            # создаём пустые output-файлы, чтобы downstream-пайплайн не падал
            if args.force:
                for pth in [args.out_normal, args.out_inverted]:
                    if os.path.exists(pth):
                        os.remove(pth)

            ensure_parent_and_touch(args.out_normal, truncate=False)
            ensure_parent_and_touch(args.out_inverted, truncate=False)

            print("Created empty outputs:")
            print(" -", args.out_normal)
            print(" -", args.out_inverted)
            return
    else:
        print("[WARN] questions file not provided or empty; completeness check skipped.")

    uids = intersect_uids(a_rows, b_rows, args.field_a, args.field_b)

    a_by_uid = {r.get("uid"): r for r in a_rows if r.get("uid")}
    b_by_uid = {r.get("uid"): r for r in b_rows if r.get("uid")}

    if args.force:
        for pth in [args.out_normal, args.out_inverted]:
            if os.path.exists(pth):
                os.remove(pth)

    saved_normal = run_batch(
        order="normal",
        uids=uids,
        a_by_uid=a_by_uid,
        b_by_uid=b_by_uid,
        field_a=args.field_a,
        field_b=args.field_b,
        api_url=args.api_url,
        api_key=api_key,
        judge_model=args.judge_model,
        q_map=q_map,
        question_field=args.question_field,
        out_path=args.out_normal,
        max_workers=args.max_workers,
        include_snippets=args.include_snippets,
        snippets_field=args.snippets_field,
        include_relevant_context=args.include_relevant_context,
        relevant_context_field=args.relevant_context_field,
        relevant_block_ids_field=args.relevant_block_ids_field,
        relevant_block_reasons_field=args.relevant_block_reasons_field,
        relevant_coverage_note_field=args.relevant_coverage_note_field,
        context_status_field=args.context_status_field,
        include_file_context=args.include_file_context,
        file_path_field=args.file_path_field,
        repo_jsonl_field=args.repo_jsonl_field,
        max_file_context_chars=args.max_file_context_chars,
        retries=args.retries,
        timeout=args.timeout,
        force=args.force,
        limit=args.limit,
        model_a_name=name_a,
        model_b_name=name_b,
    )

    saved_invert = run_batch(
        order="inverted",
        uids=uids,
        a_by_uid=a_by_uid,
        b_by_uid=b_by_uid,
        field_a=args.field_a,
        field_b=args.field_b,
        api_url=args.api_url,
        api_key=api_key,
        judge_model=args.judge_model,
        q_map=q_map,
        question_field=args.question_field,
        out_path=args.out_inverted,
        max_workers=args.max_workers,
        include_snippets=args.include_snippets,
        snippets_field=args.snippets_field,
        include_relevant_context=args.include_relevant_context,
        relevant_context_field=args.relevant_context_field,
        relevant_block_ids_field=args.relevant_block_ids_field,
        relevant_block_reasons_field=args.relevant_block_reasons_field,
        relevant_coverage_note_field=args.relevant_coverage_note_field,
        context_status_field=args.context_status_field,
        include_file_context=args.include_file_context,
        file_path_field=args.file_path_field,
        repo_jsonl_field=args.repo_jsonl_field,
        max_file_context_chars=args.max_file_context_chars,
        retries=args.retries,
        timeout=args.timeout,
        force=args.force,
        limit=args.limit,
        model_a_name=name_a,
        model_b_name=name_b,
    )

    print(f"Saved normal: {saved_normal}")
    print(f"Saved inverted: {saved_invert}")
    print("Outputs:", args.out_normal, args.out_inverted)

    compute_agreement(args.out_normal, args.out_inverted)


if __name__ == "__main__":
    main()

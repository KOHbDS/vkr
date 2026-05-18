# tools/hf_bm25_search.py

"""
Semantic kNN search по локальной базе кода через Elasticsearch.
Максимально близко к оригинальному Text2CodeSearchTool_v1.
"""

import os
import json
import time
import requests
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool


# ═══════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ ИЗ ENV
# ═══════════════════════════════════════════════════════════════════════════

ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
ELASTICSEARCH_INDEX = os.getenv("ELASTICSEARCH_INDEX", "deepresearch_hf")
ELASTICSEARCH_USER = os.getenv("ELASTICSEARCH_USER", None)
ELASTICSEARCH_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD", None)

EMBEDDER_URL = os.getenv("EMBEDDER_URL", "https://aiar01.finam.ru/api/embedder/v1/embeddings")
EMBEDDER_MODEL = os.getenv("EMBEDDER_MODEL", "KodaEmbed")
EMBEDDER_TIMEOUT = int(os.getenv("EMBEDDER_TIMEOUT", "300"))
EMBEDDER_RETRIES = int(os.getenv("EMBEDDER_RETRIES", "5"))

# ═══════════════════════════════════════════════════════════════════════════
# HELPER: Elasticsearch Client (lazy loading)
# ═══════════════════════════════════════════════════════════════════════════

_ES_CLIENT = None

def _get_es_client():
    """Lazy initialization of Elasticsearch client."""
    global _ES_CLIENT
    
    if _ES_CLIENT is None:
        try:
            from elasticsearch import Elasticsearch
            
            auth = None
            if ELASTICSEARCH_USER and ELASTICSEARCH_PASSWORD:
                auth = (ELASTICSEARCH_USER, ELASTICSEARCH_PASSWORD)
            
            _ES_CLIENT = Elasticsearch(
                ELASTICSEARCH_URL,
                basic_auth=auth,
                verify_certs=False,
                request_timeout=30,
                max_retries=2,
                retry_on_timeout=True,
            )
            
            # Проверка подключения
            if not _ES_CLIENT.ping():
                raise ConnectionError(f"Cannot connect to Elasticsearch at {ELASTICSEARCH_URL}")
                
        except ImportError:
            raise ImportError(
                "Elasticsearch package not installed. "
                "Install with: pip install elasticsearch"
            )
        except Exception as e:
            raise ConnectionError(f"Elasticsearch connection failed: {e}")
    
    return _ES_CLIENT


# ═══════════════════════════════════════════════════════════════════════════
# HELPER: Embeddings with retry logic
# ═══════════════════════════════════════════════════════════════════════════

def _embed_query(query: str) -> List[float]:
    """
    Получить эмбеддинг текста через API с retry logic.
    
    Args:
        query: Текст для эмбеддинга
    
    Returns:
        List[float]: Вектор эмбеддинга
    
    Raises:
        RuntimeError: Если все попытки провалились
    """
    payload = {
        "model": EMBEDDER_MODEL,
        "input": [query]
    }
    
    delay = 1.0
    last_err = None
    
    for attempt in range(1, EMBEDDER_RETRIES + 1):
        try:
            r = requests.post(
                EMBEDDER_URL,
                json=payload,
                timeout=EMBEDDER_TIMEOUT
            )
            r.raise_for_status()
            data = r.json()
            vec = data["data"][0]["embedding"]
            return vec
            
        except Exception as e:
            last_err = e
            if attempt < EMBEDDER_RETRIES:
                time.sleep(delay)
                delay = min(delay * 2, 30)
            else:
                raise RuntimeError(
                    f"Failed to get embeddings after {EMBEDDER_RETRIES} attempts. "
                    f"Last error: {last_err}"
                )


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TOOL: LangChain Tool Wrapper
# ═══════════════════════════════════════════════════════════════════════════

@tool
def HFLocalSearchTool(query: str) -> str:
    """
    Семантический поиск по локальной базе кода через Elasticsearch.

    Ограничения:
    - всегда возвращает top-2 результата
    - query должен быть естественно-языковым запросом по содержимому
    - file_path и имена файлов не следует использовать как основной способ поиска

    Returns:
        str: JSONL, одна запись на строку
    """
    try:
        es = _get_es_client()
        query_vector = _embed_query(query)

        fields = [
            "file_extension",
            "file_path",
            "project_name",
            "repo_path",
            "snippet_text",
        ]

        response = es.search(
            index=ELASTICSEARCH_INDEX,
            size=2,
            knn={
                "field": "embedding",
                "query_vector": query_vector,
                "k": 2,
                "num_candidates": 10
            },
            _source=fields
        )

        hits = response.get("hits", {}).get("hits", [])

        docs: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {}) or {}
            doc = {
                "_score": hit.get("_score"),
                "file_extension": source.get("file_extension"),
                "file_path": source.get("file_path"),
                "project_name": source.get("project_name"),
                "repo_path": source.get("repo_path"),
                "snippet_text": source.get("snippet_text"),
            }
            docs.append(doc)

        return "\n".join(json.dumps(d, ensure_ascii=False) for d in docs) or ""

    except ConnectionError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


import json
from typing import List, Dict, Any
from elasticsearch import ConnectionError

@tool
def HFLocalBM25SearchTool(query: str) -> str:
    """
    Лексический поиск по локальной базе кода через Elasticsearch (BM25).

    Ограничения:
    - всегда возвращает top-2 результата
    - query должен быть естественно-языковым запросом по содержимому
    - file_path и имена файлов не используются как основной способ поиска

    Returns:
        str: JSONL, одна запись на строку
    """
    try:
        es = _get_es_client()

        fields = [
            "file_extension",
            "file_path",
            "project_name",
            "repo_path",
            "snippet_text",
        ]

        response = es.search(
            index=ELASTICSEARCH_INDEX,
            size=2,
            query={
                "bool": {
                    "should": [
                        {
                            "match_phrase": {
                                "snippet_text": {
                                    "query": query,
                                    "boost": 5.0
                                }
                            }
                        },
                        {
                            "match": {
                                "snippet_text": {
                                    "query": query,
                                    "operator": "or",
                                    "boost": 3.0
                                }
                            }
                        },
                        {
                            "match": {
                                "project_name": {
                                    "query": query,
                                    "boost": 0.3
                                }
                            }
                        },
                        {
                            "match": {
                                "repo_path": {
                                    "query": query,
                                    "boost": 0.2
                                }
                            }
                        },
                        {
                            "match": {
                                "file_extension": {
                                    "query": query,
                                    "boost": 0.1
                                }
                            }
                        }
                    ],
                    "minimum_should_match": 1
                }
            },
            _source=fields
        )

        hits = response.get("hits", {}).get("hits", [])

        docs: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {}) or {}
            doc = {
                "_score": hit.get("_score"),
                "file_extension": source.get("file_extension"),
                "file_path": source.get("file_path"),
                "project_name": source.get("project_name"),
                "repo_path": source.get("repo_path"),
                "snippet_text": source.get("snippet_text"),
            }
            docs.append(doc)

        return "\n".join(json.dumps(d, ensure_ascii=False) for d in docs) or ""

    except ConnectionError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)

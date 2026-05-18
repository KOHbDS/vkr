import json
from typing import List, Dict, Any
from elasticsearch import ConnectionError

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

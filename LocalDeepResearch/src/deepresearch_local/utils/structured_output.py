# utils/structured_output.py

"""
Генерация структурированного вывода от LLM (tool calling / JSON mode).
"""

import json
import re
from typing import List, Dict, Any
from langchain_core.messages import BaseMessage

from ..configuration import Configuration
from .context_helpers import get_llm


def parse_xml_tool_calls(content: str) -> List[Dict]:
    """
    Парсинг XML-style tool calls для fallback.

    Args:
        content: Текст ответа LLM

    Returns:
        list: Список распарсенных tool calls
    """
    if not content or "<function=" not in content:
        return []
    
    tool_calls = []
    function_pattern = r'<function=(\w+)>(.*?)</function>'
    param_pattern = r'<parameter=(\w+)>(.*?)</parameter>'
    
    for idx, match in enumerate(re.finditer(function_pattern, content, re.DOTALL)):
        tool_name = match.group(1)
        function_body = match.group(2)
        
        args = {}
        for param_match in re.finditer(param_pattern, function_body):
            param_name = param_match.group(1)
            param_value = param_match.group(2).strip()
            args[param_name] = param_value
        
        tool_call = {
            "id": f"call_{abs(hash(tool_name + str(args) + str(idx))) % 100000000:08x}",
            "type": "function",
            "name": tool_name,
            "function": {"name": tool_name, "arguments": json.dumps(args, ensure_ascii=False)}
        }
        tool_calls.append(tool_call)
    
    return tool_calls


def generate_search_query_with_structured_output(
    configurable: Configuration,
    messages: List[BaseMessage],
    tool_class,
    fallback_query: str,
    tool_query_field: str,
    json_query_field: str,
):
    """
    Генерация структурированного вывода с отладкой структуры tool call.

    Args:
        configurable: Конфигурация
        messages: Список сообщений для LLM
        tool_class: Класс tool для binding
        fallback_query: Запрос по умолчанию при ошибке
        tool_query_field: Имя поля в tool для извлечения данных
        json_query_field: Имя поля в JSON для извлечения данных

    Returns:
        dict: Структурированный результат
    """
    
    if configurable.use_tool_calling:
        llm = get_llm(configurable).bind_tools([tool_class])
        
        tool_name = getattr(tool_class, 'name', str(tool_class))
        tool_schema = getattr(tool_class, 'args_schema', None)
        tool_fields = list(tool_schema.model_fields.keys()) if tool_schema and hasattr(tool_schema, 'model_fields') else []
        
        result = llm.invoke(messages)

        if not getattr(result, "tool_calls", None):
            return {tool_query_field: fallback_query}
        
        try:
            tool_call = result.tool_calls[0]
            
            tool_data = None
            
            # Способ 1: dict["args"]
            if isinstance(tool_call, dict) and "args" in tool_call:
                tool_data = tool_call["args"]
            
            # Способ 2: attribute .args
            elif hasattr(tool_call, "args"):
                tool_data = tool_call.args
            
            # Способ 3: dict["function"]["arguments"]
            elif isinstance(tool_call, dict) and "function" in tool_call:
                func = tool_call["function"]
                if isinstance(func, dict) and "arguments" in func:
                    args_str = func["arguments"]
                    tool_data = json.loads(args_str) if isinstance(args_str, str) else args_str
                else:
                    raise KeyError("No arguments in function dict")
            
            # Способ 4: attribute .function.arguments
            elif hasattr(tool_call, "function"):
                func = tool_call.function
                if hasattr(func, "arguments"):
                    args_str = func.arguments
                    tool_data = json.loads(args_str) if isinstance(args_str, str) else args_str
                else:
                    raise AttributeError("No arguments in function attr")
            
            else:
                raise KeyError("Unknown tool_call structure")
            
            if tool_data is None:
                raise ValueError("tool_data is None after all attempts")
            
            return tool_data
            
        except (IndexError, KeyError, TypeError, AttributeError, ValueError, json.JSONDecodeError) as e:
            return {tool_query_field: fallback_query}
    
    else:
        # JSON MODE
        llm = get_llm(configurable)
        
        result = llm.invoke(messages)
        content = result.content
        
        try:
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            parsed_json = json.loads(content)
            
            return parsed_json
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            return {json_query_field: fallback_query}

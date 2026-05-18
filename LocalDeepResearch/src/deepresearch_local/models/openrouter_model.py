# models/openrouter_model.py

"""
Custom LangChain wrapper for OpenRouter models via LiteLLM proxy.
Supports: Claude, GPT-4, Gemini, GLM-4.6, etc.
"""

import requests
from typing import Any, List, Optional
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.runnables import RunnableBinding
from pydantic import Field


class OpenRouterModel(BaseChatModel):
    """
    LangChain wrapper for OpenRouter models via LiteLLM proxy.
    
    Example usage:
        llm = OpenRouterModel(
            model="openrouter/z-ai/glm-4.6",
            base_url="https://litellm.finam.ru/v1",
            api_key="your-litellm-key"
        )
    """
    
    model: str = Field(
        default="openrouter/z-ai/glm-4.6",
        description="Model identifier (e.g., openrouter/anthropic/claude-3.5-sonnet)"
    )
    base_url: str = Field(
        default="https://litellm.finam.ru/v1",
        description="LiteLLM proxy base URL"
    )
    api_key: str = Field(
        default="",
        description="LiteLLM API key"
    )
    timeout: int = Field(
        default=300,
        ge=30,
        le=600,
        description="Request timeout in seconds"
    )
    max_tokens: int = Field(
        default=8000,
        ge=256,
        le=32000,
        description="Maximum tokens in response"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )
    
    def _convert_messages(self, messages: List[BaseMessage]) -> List[dict]:
        """Convert LangChain messages to OpenAI-compatible format."""
        converted = []
        
        for m in messages:
            # Маппинг типов LangChain → OpenAI
            role_map = {
                "human": "user",
                "ai": "assistant",
                "system": "system",
                "tool": "tool",
            }
            role = role_map.get(m.type, "user")
            
            # Базовое сообщение
            msg = {
                "role": role,
                "content": m.content or ""  # Обработка None
            }
            
            # Добавляем tool_calls если есть
            if hasattr(m, "additional_kwargs"):
                tool_calls = m.additional_kwargs.get("tool_calls")
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                
                # Для tool результатов нужен tool_call_id
                if role == "tool" and "tool_call_id" in m.additional_kwargs:
                    msg["tool_call_id"] = m.additional_kwargs["tool_call_id"]
            
            converted.append(msg)
        
        return converted
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate response from OpenRouter via LiteLLM proxy."""
        
        # Собираем payload
        payload = {
            "model": self.model,
            "messages": self._convert_messages(messages),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "reasoning": {'effort': 'none'}
        }
        
        # Добавляем stop sequences если указаны
        if stop:
            payload["stop"] = stop
        
        # Добавляем tools если переданы
        if "tools" in kwargs:
            payload["tools"] = kwargs["tools"]
            # Принудительно включаем tool_choice для некоторых моделей
            if kwargs.get("tool_choice"):
                payload["tool_choice"] = kwargs["tool_choice"]
        
        # Headers для LiteLLM
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        try:
            # POST запрос к LiteLLM прокси
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            
            # Парсим ответ (OpenAI format)
            msg_data = data["choices"][0]["message"]
            
            # Извлекаем content (может быть None у некоторых моделей)
            content = msg_data.get("content")
            if content is None:
                content = ""
            
            # Извлекаем tool_calls если есть
            tool_calls = msg_data.get("tool_calls", [])
            
            # Создаем AIMessage
            message = AIMessage(
                content=content,
                additional_kwargs={
                    "tool_calls": tool_calls if tool_calls else [],
                    # Некоторые модели возвращают reasoning
                    "reasoning_content": msg_data.get("reasoning_content"),
                }
            )
            
            # Устанавливаем tool_calls напрямую (для LangChain)
            if tool_calls:
                message.tool_calls = tool_calls
            
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])
            
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"OpenRouter API timeout after {self.timeout}s. "
                f"Model: {self.model}"
            )
        except requests.exceptions.HTTPError as e:
            error_detail = ""
            try:
                error_data = e.response.json()
                error_detail = error_data.get("error", {}).get("message", str(e))
            except:
                error_detail = str(e)
            
            raise RuntimeError(
                f"OpenRouter API error: {error_detail}\n"
                f"Model: {self.model}\n"
                f"Status: {e.response.status_code}"
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"OpenRouter request failed: {e}")
        except (KeyError, IndexError) as e:
            raise RuntimeError(
                f"Failed to parse OpenRouter response: {e}\n"
                f"Response: {data if 'data' in locals() else 'N/A'}"
            )
    
    def bind_tools(
        self,
        tools: List[Any],
        **kwargs: Any,
    ) -> RunnableBinding:
        """
        Bind tools to the model for tool calling.
        
        Supports OpenAI-style tool calling through LiteLLM.
        """
        from langchain_core.utils.function_calling import convert_to_openai_tool
        
        # Конвертируем LangChain tools → OpenAI format
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        
        return RunnableBinding(
            bound=self,
            kwargs={"tools": formatted_tools, **kwargs},
        )
    
    @property
    def _llm_type(self) -> str:
        """Return identifier for this LLM type."""
        return "openrouter"
    
    @property
    def _identifying_params(self) -> dict:
        """Return identifying parameters for logging/caching."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

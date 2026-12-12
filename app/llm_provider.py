"""Multi-LLM provider abstraction supporting Groq (cloud) and Ollama (local-only)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""


class LLMConfigurationError(LLMProviderError):
    """Raised when provider credentials or configuration are missing/invalid."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the provider returns HTTP 429 rate limit."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM request times out."""


class LLMConnectionError(LLMProviderError):
    """Raised when the provider endpoint or local model is unreachable."""


class LLMResponseError(LLMProviderError):
    """Raised when the LLM returns empty, malformed JSON, or invalid schema output."""


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize closing delimiter tags in untrusted customer input."""
    return text.replace("</customer_inquiry>", "[/customer_inquiry]").replace(
        "<customer_inquiry>", "[customer_inquiry]"
    )


def parse_json_payload(raw_text: str, schema_model: type[T]) -> T:
    """Parse raw LLM text into JSON (handling code fences) and validate via Pydantic."""
    if not raw_text or not raw_text.strip():
        raise LLMResponseError("LLM returned an empty response.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        brace_match = re.search(r"\{[\s\S]*\}", cleaned)
        if not brace_match:
            raise LLMResponseError("LLM response did not contain valid JSON.")
        try:
            data = json.loads(brace_match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"Malformed JSON from LLM: {exc}") from exc

    if not isinstance(data, dict):
        raise LLMResponseError("Expected a JSON object from LLM response.")

    try:
        return schema_model.model_validate(data)
    except ValidationError as exc:
        raise LLMResponseError(f"LLM JSON failed schema validation: {exc}") from exc


class BaseLLMProvider(ABC):
    """Abstract interface for structured JSON generation."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        """Send prompts to the LLM and return a validated Pydantic instance."""


class GroqProvider(BaseLLMProvider):
    """Groq OpenAI-compatible cloud API provider."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        timeout: int = 30,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key or api_key == "your_groq_api_key_here":
            raise LLMConfigurationError(
                "GROQ_API_KEY is not configured. Set a valid key in .env or switch to Ollama."
            )
        self.provider_name = "groq"
        self.model_name = model_name
        self._api_key = api_key
        self._timeout = timeout
        self._http_client = http_client

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    self.API_URL, json=payload, headers=headers, timeout=self._timeout
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(self.API_URL, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Groq request timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(f"Failed to reach Groq API: {exc}") from exc

        if response.status_code in (401, 403):
            raise LLMConfigurationError(
                "Groq API authentication failed. Verify GROQ_API_KEY."
            )
        if response.status_code == 429:
            raise LLMRateLimitError(
                "Groq API rate limit exceeded. Please wait and try again."
            )
        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise LLMProviderError(
                f"Groq API error (HTTP {response.status_code}): {detail}"
            )

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(
                "Unexpected response structure from Groq API."
            ) from exc

        return parse_json_payload(content, response_model)


class OllamaProvider(BaseLLMProvider):
    """Local-only Ollama LLM provider. Never sends data to external cloud APIs."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        timeout: int = 60,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http_client = http_client

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": response_model.model_json_schema(),
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    url, json=payload, timeout=self._timeout
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Ollama request timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Cannot connect to local Ollama server at {self._base_url}. "
                "Ensure Ollama is running."
            ) from exc

        if response.status_code == 404:
            raise LLMConnectionError(
                f"Ollama model '{self.model_name}' was not found locally. "
                "Verify the model is pulled in Ollama."
            )
        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise LLMProviderError(
                f"Ollama error (HTTP {response.status_code}): {detail}"
            )

        try:
            body = response.json()
            content = body["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMResponseError(
                "Unexpected response structure from Ollama."
            ) from exc

        return parse_json_payload(content, response_model)


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            if isinstance(data.get("error"), dict):
                return str(data["error"].get("message", response.text[:200]))
            if "error" in data:
                return str(data["error"])
    except ValueError:
        pass
    return response.text[:200] or "Unknown error"


def get_llm_provider(
    provider_name: str | None = None,
    settings: Settings | None = None,
) -> BaseLLMProvider:
    """Instantiate the requested LLM provider without automatic cloud fallback."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.llm_provider).strip().lower()

    if selected == "groq":
        return GroqProvider(
            api_key=cfg.groq_api_key,
            model_name=cfg.groq_model,
            timeout=cfg.request_timeout,
        )
    if selected == "ollama":
        return OllamaProvider(
            base_url=cfg.ollama_base_url,
            model_name=cfg.ollama_model,
            timeout=max(cfg.request_timeout, 60),
        )
    raise LLMConfigurationError(
        f"Unsupported LLM provider '{selected}'. Choose 'groq' or 'ollama'."
    )

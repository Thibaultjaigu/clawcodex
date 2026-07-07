"""Requesty provider implementation.

Requesty exposes an OpenAI-compatible API at https://router.requesty.ai/v1
that routes models from many vendors (OpenAI, Anthropic, Google, DeepSeek, etc.).
Model names follow ``vendor/model`` (e.g. ``openai/gpt-4o-mini``).
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from openai import OpenAI  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    OpenAI = None

from .openai_compatible import OpenAICompatibleProvider


class RequestyProvider(OpenAICompatibleProvider):
    """Requesty provider using the OpenAI SDK against the Requesty base URL."""

    DEFAULT_BASE_URL = "https://router.requesty.ai/v1"

    def __init__(
        self, api_key: str, base_url: Optional[str] = None, model: Optional[str] = None
    ):
        """Initialize Requesty provider.

        Args:
            api_key: Requesty API key (from https://app.requesty.ai/api-keys)
            base_url: Base URL (optional, defaults to https://router.requesty.ai/v1)
            model: Default model in ``vendor/model`` form (default: openai/gpt-4o-mini)
        """
        super().__init__(
            api_key,
            base_url or self.DEFAULT_BASE_URL,
            model or "openai/gpt-4o-mini",
        )

    def _create_client(self) -> Any:
        """Create OpenAI SDK client pointed at Requesty."""
        if OpenAI is None:  # pragma: no cover
            raise ModuleNotFoundError(
                "openai package is not installed. Install optional dependencies to use RequestyProvider."
            )
        kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url or self.DEFAULT_BASE_URL,
        }
        # Optional ranking/attribution headers honored by Requesty.
        import os
        default_headers: dict[str, str] = {}
        referer = os.environ.get("REQUESTY_HTTP_REFERER")
        title = os.environ.get("REQUESTY_X_TITLE")
        if referer:
            default_headers["HTTP-Referer"] = referer
        if title:
            default_headers["X-Title"] = title
        if default_headers:
            kwargs["default_headers"] = default_headers

        if os.environ.get("CLAWCODEX_SSL_VERIFY", "").lower() in ("0", "false", "no"):
            import httpx
            kwargs["http_client"] = httpx.Client(verify=False)
        return OpenAI(**kwargs)

    def get_available_models(self) -> list[str]:
        """Curated popular Requesty model IDs ∪ the endpoint's live list.

        Requesty's hosted catalog churns (INTEG-1): the live list is
        discovered via the non-blocking TTL cache and merged over this
        curated starting point; any valid ``vendor/model`` ID is accepted
        regardless.
        """
        from src.providers.model_discovery import discovered_models

        return discovered_models(
            "requesty",
            getattr(self, "base_url", None) or "https://router.requesty.ai/v1",
            getattr(self, "api_key", None) or None,
            "openai-compatible",
            self._curated_models(),
            mode="hybrid",  # curation first, live catalog merged over
        )

    @staticmethod
    def _curated_models() -> list[str]:
        return [
            # OpenAI
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            # Anthropic
            "anthropic/claude-sonnet-4-5",
            # Google
            "google/gemini-2.5-flash",
            # DeepSeek
            "deepseek/deepseek-chat",
        ]

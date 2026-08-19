"""
Single chokepoint for all LLM calls.

No node/tool should import ChatOpenAI or ChatGoogleGenerativeAI directly.
All LLM calls go through ModelRouter so fallback behavior and model-usage
logging stay consistent everywhere.
"""

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger("model_router")


class ModelRouter:
    def __init__(
        self,
        primary: BaseChatModel | None = None,
        fallback: BaseChatModel | None = None,
    ):
        # Primary: Gemini
        self.primary = primary or ChatGoogleGenerativeAI(
            model=settings.primary_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        )

        # Fallback: OpenAI
        self.fallback = fallback or ChatOpenAI(
            model=settings.fallback_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

        self.last_model_used: str | None = None

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        try:
            result = self.primary.invoke(messages, **kwargs)

            self.last_model_used = settings.primary_model

            return result

        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Primary model %s failed (%s), falling back to %s",
                settings.primary_model,
                type(e).__name__,
                settings.fallback_model,
            )

            result = self.fallback.invoke(messages, **kwargs)

            self.last_model_used = settings.fallback_model

            return result

    def with_structured_output(
        self,
        schema,
        **kwargs: Any,
    ) -> "StructuredModelRouter":
        """Return a structured-output router with the same fallback behavior."""

        return StructuredModelRouter(
            primary=self.primary.with_structured_output(schema, **kwargs),
            fallback=self.fallback.with_structured_output(schema, **kwargs),
            router=self,
        )


class StructuredModelRouter:
    """Structured-output wrapper that preserves primary/fallback behavior."""

    def __init__(self, primary, fallback, router: ModelRouter):
        self._primary = primary
        self._fallback = fallback
        self._router = router

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        try:
            result = self._primary.invoke(messages, **kwargs)

            self._router.last_model_used = settings.primary_model

            return result

        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Primary structured call failed (%s), falling back to %s",
                type(e).__name__,
                settings.fallback_model,
            )

            result = self._fallback.invoke(messages, **kwargs)

            self._router.last_model_used = settings.fallback_model

            return result
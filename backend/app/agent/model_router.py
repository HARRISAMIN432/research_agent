"""
Single chokepoint for all LLM calls.

No node/tool should import ChatOpenAI, ChatGoogleGenerativeAI, or
ChatGroq directly. All LLM calls go through ModelRouter so fallback
behavior and model-usage logging stay consistent everywhere.

PRIMARY: Gemini (Google) - fastest and most reliable
FALLBACK: Groq - fast but rate-limited
LAST RESORT: OpenAI - expensive but always available
"""

import logging
import time
from typing import Any, Optional
from threading import Lock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger("model_router")

# Import your working key manager
from app.agent.key_manager import SequentialKeyManager

# Global key managers (persist across calls)
_groq_key_manager: Optional[SequentialKeyManager] = None
_google_key_manager: Optional[SequentialKeyManager] = None
_throttle_lock = Lock()

# Per-key throttling (not global)
_last_groq_call_at_by_key: dict[str, float] = {}
_last_gemini_call_at_by_key: dict[str, float] = {}
MIN_GROQ_INTERVAL_SECONDS = 4.0
MIN_GEMINI_INTERVAL_SECONDS = 1.0  # Gemini has higher rate limits


def _get_groq_manager() -> SequentialKeyManager:
    """Initialize or return the Groq key manager."""
    global _groq_key_manager
    if _groq_key_manager is None:
        _groq_key_manager = SequentialKeyManager(settings.groq_api_keys)
        logger.info(f"Groq key manager initialized with {len(_groq_key_manager.keys)} keys")
    return _groq_key_manager


def _get_google_manager() -> SequentialKeyManager:
    """Initialize or return the Google key manager."""
    global _google_key_manager
    if _google_key_manager is None:
        _google_key_manager = SequentialKeyManager(settings.google_api_keys)
        logger.info(f"Google key manager initialized with {len(_google_key_manager.keys)} keys")
    return _google_key_manager


def _throttle_groq(api_key: str) -> None:
    """Throttle Groq calls per-key (4 second cooldown per key)."""
    with _throttle_lock:
        last_call = _last_groq_call_at_by_key.get(api_key, 0.0)
        elapsed = time.monotonic() - last_call
        wait = MIN_GROQ_INTERVAL_SECONDS - elapsed if elapsed < MIN_GROQ_INTERVAL_SECONDS else 0.0
        _last_groq_call_at_by_key[api_key] = time.monotonic() + wait
    if wait > 0:
        logger.debug("Throttling Groq key ...%s for %.1fs", api_key[-4:], wait)
        time.sleep(wait)


def _throttle_gemini(api_key: str) -> None:
    """Throttle Gemini calls per-key (1 second cooldown per key)."""
    with _throttle_lock:
        last_call = _last_gemini_call_at_by_key.get(api_key, 0.0)
        elapsed = time.monotonic() - last_call
        wait = MIN_GEMINI_INTERVAL_SECONDS - elapsed if elapsed < MIN_GEMINI_INTERVAL_SECONDS else 0.0
        _last_gemini_call_at_by_key[api_key] = time.monotonic() + wait
    if wait > 0:
        logger.debug("Throttling Gemini key ...%s for %.1fs", api_key[-4:], wait)
        time.sleep(wait)


class ModelRouter:
    def __init__(
        self,
        primary: BaseChatModel | None = None,
        fallback: BaseChatModel | None = None,
    ):
        # Get key managers (singleton, persist across calls)
        self.groq_key_manager = _get_groq_manager()
        self.google_key_manager = _get_google_manager()
        
        # PRIMARY: Gemini (Google) - fast and reliable
        self.gemini = self._create_google_model()
        
        # FALLBACK: Groq - fast but rate-limited
        self.groq = self._create_groq_model()
        
        # LAST RESORT: OpenAI - expensive but always available
        self.openai = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

        # Order: Gemini (primary) -> Groq (fallback) -> OpenAI (last resort)
        self.models: list[tuple[str, BaseChatModel]] = [
            ("gemini", self.gemini),
            ("groq", self.groq),
            ("openai", self.openai),
        ]

        self.last_model_used: str | None = None
        
    def _get_current_groq_key(self) -> Optional[str]:
        """Get the current Groq API key from the manager."""
        return self.groq_key_manager.get_current_key()
    
    def _get_current_google_key(self) -> Optional[str]:
        """Get the current Google API key from the manager."""
        return self.google_key_manager.get_current_key()
        
    def _create_groq_model(self) -> ChatGroq:
        """Create Groq model with current key."""
        key = self.groq_key_manager.get_current_key()
        if not key:
            logger.warning("No available Groq keys left")
            # Return a dummy model that will fail fast
            return ChatGroq(
                model=settings.groq_model,
                api_key="invalid_key",
                temperature=0,
            )
        logger.info(f"Using Groq key: {self.groq_key_manager.current_key_short} (remaining: {self.groq_key_manager.remaining_keys})")
        return ChatGroq(
            model=settings.groq_model,
            api_key=key,
            max_retries=0,
            temperature=0,
        )
    
    def _create_google_model(self) -> ChatGoogleGenerativeAI:
        """Create Google model with current key."""
        key = self.google_key_manager.get_current_key()
        if not key:
            logger.warning("No available Google keys left")
            # Return a dummy model that will fail fast
            return ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key="invalid_key",
                temperature=0,
            )
        logger.info(f"Using Google key: {self.google_key_manager.current_key_short} (remaining: {self.google_key_manager.remaining_keys})")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=key,
            max_retries=0,
            temperature=0,
        )
    
    def _rotate_groq_key(self):
        """Rotate to the next available Groq key."""
        self.groq_key_manager.mark_current_key_failed()
        self.groq = self._create_groq_model()
        # Update the models list
        self.models[1] = ("groq", self.groq)  # Groq is now at index 1
        
    def _rotate_google_key(self):
        """Rotate to the next available Google key."""
        self.google_key_manager.mark_current_key_failed()
        self.gemini = self._create_google_model()
        # Update the models list
        self.models[0] = ("gemini", self.gemini)  # Gemini is now at index 0

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        last_error: Exception | None = None

        for model_name, model in self.models:
            # Apply throttling per model
            if model_name == "groq":
                current_key = self._get_current_groq_key()
                if current_key:
                    _throttle_groq(current_key)
            elif model_name == "gemini":
                current_key = self._get_current_google_key()
                if current_key:
                    _throttle_gemini(current_key)
                
            try:
                result = model.invoke(messages, **kwargs)
                
                # On success, log which key was used
                if model_name == "groq":
                    logger.info(f"Groq call succeeded with key: {self.groq_key_manager.current_key_short}")
                elif model_name == "gemini":
                    logger.info(f"Gemini call succeeded with key: {self.google_key_manager.current_key_short}")
                elif model_name == "openai":
                    logger.info("OpenAI call succeeded")

                self.last_model_used = model_name
                return result

            except Exception as e:  # noqa: BLE001
                last_error = e
                
                # Mark failure and rotate to next key
                if model_name == "groq":
                    logger.warning(f"Groq key {self.groq_key_manager.current_key_short} failed: {e}")
                    self._rotate_groq_key()
                elif model_name == "gemini":
                    logger.warning(f"Google key {self.google_key_manager.current_key_short} failed: {e}")
                    self._rotate_google_key()

                logger.warning(
                    "Model %s failed (%s), trying next model/key",
                    model_name,
                    type(e).__name__,
                )

        # All models failed.
        raise RuntimeError(
            "All configured LLM providers failed"
        ) from last_error

    def with_structured_output(
        self,
        schema,
        **kwargs: Any,
    ) -> "StructuredModelRouter":
        """Return a structured-output router with the same fallback behavior."""

        structured_models = [
            (
                model_name,
                model.with_structured_output(schema, **kwargs),
            )
            for model_name, model in self.models
        ]

        return StructuredModelRouter(
            models=structured_models,
            router=self,
        )


class StructuredModelRouter:
    """Structured-output wrapper preserving the same fallback chain."""

    def __init__(
        self,
        models: list[tuple[str, Any]],
        router: ModelRouter,
    ):
        self._models = models
        self._router = router

    def _get_current_groq_key(self) -> Optional[str]:
        """Get the current Groq API key being used."""
        return self._router.groq_key_manager.get_current_key()
    
    def _get_current_google_key(self) -> Optional[str]:
        """Get the current Google API key being used."""
        return self._router.google_key_manager.get_current_key()

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        last_error: Exception | None = None

        for model_name, model in self._models:
            # Apply throttling per model
            if model_name == "groq":
                current_key = self._get_current_groq_key()
                if current_key:
                    _throttle_groq(current_key)
            elif model_name == "gemini":
                current_key = self._get_current_google_key()
                if current_key:
                    _throttle_gemini(current_key)
                    
            try:
                result = model.invoke(messages, **kwargs)
                
                # On success, log which key was used
                if model_name == "groq":
                    logger.info(f"Structured Groq call succeeded with key: {self._router.groq_key_manager.current_key_short}")
                elif model_name == "gemini":
                    logger.info(f"Structured Gemini call succeeded with key: {self._router.google_key_manager.current_key_short}")
                elif model_name == "openai":
                    logger.info("Structured OpenAI call succeeded")

                self._router.last_model_used = model_name
                return result

            except Exception as e:  # noqa: BLE001
                last_error = e
                
                # Mark failure and rotate to next key
                if model_name == "groq":
                    logger.warning(f"Structured Groq key {self._router.groq_key_manager.current_key_short} failed: {e}")
                    self._router._rotate_groq_key()
                    # Update structured models
                    if self._router.groq_key_manager.has_keys:
                        self._models[1] = ("groq", self._router.groq.with_structured_output(
                            self._models[1][1].schema, **kwargs
                        ))
                        
                elif model_name == "gemini":
                    logger.warning(f"Structured Google key {self._router.google_key_manager.current_key_short} failed: {e}")
                    self._router._rotate_google_key()
                    if self._router.google_key_manager.has_keys:
                        self._models[0] = ("gemini", self._router.gemini.with_structured_output(
                            self._models[0][1].schema, **kwargs
                        ))

                logger.warning(
                    "Structured model %s failed (%s), trying next model/key",
                    model_name,
                    type(e).__name__,
                )

        raise RuntimeError(
            "All configured structured LLM providers failed"
        ) from last_error
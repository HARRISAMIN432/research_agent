"""
Single chokepoint for all LLM calls.

No node/tool should import ChatOpenAI, ChatGoogleGenerativeAI, or
ChatGroq directly. All LLM calls go through ModelRouter so fallback
behavior and model-usage logging stay consistent everywhere.
"""

import logging
import time
from typing import Any, Optional
from itertools import cycle

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger("model_router")

MIN_GROQ_INTERVAL_SECONDS = 4.0
_last_groq_call_at: float = 0.0


def _throttle_groq() -> None:
    global _last_groq_call_at
    elapsed = time.monotonic() - _last_groq_call_at
    if elapsed < MIN_GROQ_INTERVAL_SECONDS:
        wait = MIN_GROQ_INTERVAL_SECONDS - elapsed
        logger.debug("Throttling Groq call for %.1fs to stay under rate limit", wait)
        time.sleep(wait)
    _last_groq_call_at = time.monotonic()


class KeyManager:
    """Manages multiple API keys, using one key until it's exhausted."""
    
    def __init__(self, keys: list[str], key_type: str):
        """
        Args:
            keys: List of API keys
            key_type: "groq" or "google" for logging purposes
        """
        self.keys = keys
        self.key_type = key_type
        self.current_key_index = 0
        self.key_failures = {i: 0 for i in range(len(keys))}
        self.MAX_FAILURES = 3  # Mark key as exhausted after this many failures
        self.key_exhausted = [False] * len(keys)
        
    def get_next_key(self) -> Optional[str]:
        """Get the next available key that isn't exhausted."""
        # Try keys starting from current index
        for i in range(len(self.keys)):
            idx = (self.current_key_index + i) % len(self.keys)
            if not self.key_exhausted[idx]:
                self.current_key_index = idx
                return self.keys[idx]
        return None
    
    def mark_failure(self, key_index: int):
        """Mark a key as failed. If it fails too many times, mark as exhausted."""
        self.key_failures[key_index] += 1
        if self.key_failures[key_index] >= self.MAX_FAILURES:
            self.key_exhausted[key_index] = True
            logger.warning(
                "%s key %d exhausted after %d failures",
                self.key_type,
                key_index + 1,
                self.MAX_FAILURES
            )
    
    def mark_success(self, key_index: int):
        """Reset failure count on successful use."""
        self.key_failures[key_index] = 0
        
    def has_available_keys(self) -> bool:
        """Check if any keys are still available."""
        return any(not exhausted for exhausted in self.key_exhausted)
    
    def get_active_key_count(self) -> int:
        """Get number of active (non-exhausted) keys."""
        return sum(1 for exhausted in self.key_exhausted if not exhausted)


class ModelRouter:
    def __init__(
        self,
        primary: BaseChatModel | None = None,
        fallback: BaseChatModel | None = None,
    ):
        # Initialize key managers
        self.groq_key_manager = KeyManager(
            keys=settings.groq_api_keys,  # Expect list of 4 keys
            key_type="groq"
        )
        self.google_key_manager = KeyManager(
            keys=settings.google_api_keys,  # Expect list of 4 keys
            key_type="google"
        )
        
        # Initialize with first available keys
        self.groq = self._create_groq_model()
        self.gemini = self._create_google_model()
        
        self.openai = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

        self.models: list[tuple[str, BaseChatModel]] = [
            ("groq", self.groq),
            ("gemini", self.gemini),
            ("openai", self.openai),
        ]

        self.last_model_used: str | None = None
        self.current_key_index = {"groq": 0, "google": 0}
        
    def _create_groq_model(self) -> ChatGroq:
        """Create Groq model with current key."""
        key = self.groq_key_manager.get_next_key()
        if not key:
            logger.error("No available Groq keys left")
            # Return a dummy model that will fail fast
            return ChatGroq(
                model=settings.groq_model,
                api_key="invalid_key",
                temperature=0,
            )
        return ChatGroq(
            model=settings.groq_model,
            api_key=key,
            max_retries=0,
            temperature=0,
        )
    
    def _create_google_model(self) -> ChatGoogleGenerativeAI:
        """Create Google model with current key."""
        key = self.google_key_manager.get_next_key()
        if not key:
            logger.error("No available Google keys left")
            # Return a dummy model that will fail fast
            return ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key="invalid_key",
                temperature=0,
            )
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=key,
            max_retries=0,
            temperature=0,
        )
    
    def _rotate_groq_key(self):
        """Rotate to the next available Groq key."""
        self.groq = self._create_groq_model()
        # Update the models list
        self.models[0] = ("groq", self.groq)
        
    def _rotate_google_key(self):
        """Rotate to the next available Google key."""
        self.gemini = self._create_google_model()
        # Update the models list
        self.models[1] = ("gemini", self.gemini)

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        last_error: Exception | None = None

        for model_name, model in self.models:
            if model_name == "groq":
                _throttle_groq()
                
            try:
                result = model.invoke(messages, **kwargs)
                
                # Mark success for the key used
                if model_name == "groq":
                    self.groq_key_manager.mark_success(
                        self.groq_key_manager.current_key_index
                    )
                elif model_name == "gemini":
                    self.google_key_manager.mark_success(
                        self.google_key_manager.current_key_index
                    )

                self.last_model_used = model_name
                logger.info("LLM call succeeded using %s", model_name)
                return result

            except Exception as e:  # noqa: BLE001
                last_error = e
                
                # Mark failure and handle key rotation
                if model_name == "groq":
                    self.groq_key_manager.mark_failure(
                        self.groq_key_manager.current_key_index
                    )
                    # Try to rotate to next Groq key
                    if self.groq_key_manager.has_available_keys():
                        self._rotate_groq_key()
                        logger.info("Rotated to next Groq key")
                    else:
                        logger.warning("No more Groq keys available")
                        
                elif model_name == "gemini":
                    self.google_key_manager.mark_failure(
                        self.google_key_manager.current_key_index
                    )
                    if self.google_key_manager.has_available_keys():
                        self._rotate_google_key()
                        logger.info("Rotated to next Google key")
                    else:
                        logger.warning("No more Google keys available")

                logger.warning(
                    "Model %s failed (%s), trying next model",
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

    def invoke(self, messages: list[BaseMessage], **kwargs: Any):
        last_error: Exception | None = None

        for model_name, model in self._models:
            if model_name == "groq":
                _throttle_groq()
            try:
                result = model.invoke(messages, **kwargs)
                
                # Mark success for the key used
                if model_name == "groq":
                    self._router.groq_key_manager.mark_success(
                        self._router.groq_key_manager.current_key_index
                    )
                elif model_name == "gemini":
                    self._router.google_key_manager.mark_success(
                        self._router.google_key_manager.current_key_index
                    )

                self._router.last_model_used = model_name
                logger.info(
                    "Structured LLM call succeeded using %s",
                    model_name,
                )
                return result

            except Exception as e:  # noqa: BLE001
                last_error = e
                
                # Mark failure and handle key rotation
                if model_name == "groq":
                    self._router.groq_key_manager.mark_failure(
                        self._router.groq_key_manager.current_key_index
                    )
                    if self._router.groq_key_manager.has_available_keys():
                        self._router._rotate_groq_key()
                        # Update structured models
                        self._models[0] = ("groq", self._router.groq.with_structured_output(
                            self._models[0][1].schema, **kwargs
                        ))
                        
                elif model_name == "gemini":
                    self._router.google_key_manager.mark_failure(
                        self._router.google_key_manager.current_key_index
                    )
                    if self._router.google_key_manager.has_available_keys():
                        self._router._rotate_google_key()
                        self._models[1] = ("gemini", self._router.gemini.with_structured_output(
                            self._models[1][1].schema, **kwargs
                        ))

                logger.warning(
                    "Structured model %s failed (%s), trying next model",
                    model_name,
                    type(e).__name__,
                )

        raise RuntimeError(
            "All configured structured LLM providers failed"
        ) from last_error
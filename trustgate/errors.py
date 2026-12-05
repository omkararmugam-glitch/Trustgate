"""Exceptions shared by the LLM client, the quota guard and the CLI."""

from __future__ import annotations


class LLMError(RuntimeError):
    pass


class ProviderError(LLMError):
    """A non-retryable HTTP error from a provider; ``status`` is the HTTP status code."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class QuotaExhausted(LLMError):
    """A daily request or token quota is used up. Re-running after the reset resumes the run:
    completed calls are cached on disk, so only the missing calls are made."""

    def __init__(
        self,
        message: str,
        *,
        bucket: str = "",
        reason: str = "",
        provider: str = "",
        model: str = "",
    ) -> None:
        super().__init__(message)
        self.bucket = bucket
        self.reason = reason
        self.provider = provider
        self.model = model

    def named(self, provider: str, model: str) -> QuotaExhausted:
        """Same error, with the provider and model that ran out in the message."""
        return QuotaExhausted(
            f"{QUOTA_MESSAGE} (provider: {provider}, model: {model}; {self.reason})",
            bucket=self.bucket,
            reason=self.reason,
            provider=provider,
            model=model,
        )


QUOTA_MESSAGE = "daily quota reached, rerun tomorrow to resume"

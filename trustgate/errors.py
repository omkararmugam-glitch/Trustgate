"""Exceptions shared by the LLM client, the quota guard and the CLI."""

from __future__ import annotations


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """A daily request or token quota is used up. Re-running after the reset resumes the run:
    completed calls are cached on disk, so only the missing calls are made."""

    def __init__(self, message: str, *, bucket: str = "", reason: str = "") -> None:
        super().__init__(message)
        self.bucket = bucket
        self.reason = reason


QUOTA_MESSAGE = "daily quota reached, rerun tomorrow to resume"

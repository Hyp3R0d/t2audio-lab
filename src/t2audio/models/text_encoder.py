"""Text encoder interfaces and adapters for text-to-audio generation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass
class TextEncoderOutput:
    """Container for encoded text features."""

    embeddings: Any
    attention_mask: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TextEncoder(Protocol):
    """Protocol for text encoders used by the pipeline."""

    def encode(self, prompt: str, negative_prompt: str | None = None) -> TextEncoderOutput | None:
        """Encode text into conditioning features."""


class SimpleTextEncoder:
    """Deterministic fallback text encoder based on prompt hashing."""

    def __init__(self, embedding_dim: int = 256, device: str = "cpu") -> None:
        self.embedding_dim = embedding_dim
        self.device = device

    def encode(self, prompt: str, negative_prompt: str | None = None) -> TextEncoderOutput:
        """Encode a prompt into a deterministic embedding vector."""

        embeddings = encode_texts_to_tensor([f"{prompt}||{negative_prompt or ''}"], self.embedding_dim, self.device)
        return TextEncoderOutput(
            embeddings=embeddings.squeeze(0),
            attention_mask=torch.ones((self.embedding_dim,), dtype=torch.long),
            metadata={"encoder_type": "stub_hash"},
        )


class DiffusersTextEncoderAdapter:
    """Adapter for text encoder components owned by a diffusers pipeline."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self.tokenizer = getattr(pipeline, "tokenizer", None)
        self.text_encoder = getattr(pipeline, "text_encoder", None)
        self.tokenizer_2 = getattr(pipeline, "tokenizer_2", None)
        self.text_encoder_2 = getattr(pipeline, "text_encoder_2", None)
        self.language_model = getattr(pipeline, "language_model", None)

    def encode(self, prompt: str, negative_prompt: str | None = None) -> TextEncoderOutput | None:
        """Return a stable placeholder descriptor for the attached encoder."""

        has_primary = self.tokenizer is not None or self.text_encoder is not None
        has_secondary = self.tokenizer_2 is not None or self.text_encoder_2 is not None
        if not has_primary and not has_secondary and self.language_model is None:
            return None

        return TextEncoderOutput(
            embeddings=None,
            attention_mask=None,
            metadata={
                "encoder_type": "diffusers_adapter",
                "has_primary_encoder": has_primary,
                "has_secondary_encoder": has_secondary,
                "has_language_model": self.language_model is not None,
                "todo": "extract prompt embeddings through pipeline internals during training milestones",
                "prompt_preview": prompt[:80],
                "negative_prompt_preview": (negative_prompt or "")[:80],
            },
        )


def encode_texts_to_tensor(texts: list[str], embedding_dim: int, device: str | torch.device) -> torch.Tensor:
    """Encode a batch of texts into deterministic float embeddings."""

    embeddings: list[list[float]] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector: list[float] = []
        for index in range(embedding_dim):
            byte_value = digest[index % len(digest)]
            vector.append((byte_value / 127.5) - 1.0)
        embeddings.append(vector)
    return torch.tensor(embeddings, dtype=torch.float32, device=device)

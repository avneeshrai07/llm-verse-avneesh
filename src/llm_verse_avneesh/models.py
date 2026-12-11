# src/llm_verse_avneesh/models.py

from __future__ import annotations

from typing import Type, Any, Literal, Optional, List
from pydantic import BaseModel, SecretStr, model_validator, field_validator


# ─────────────────────────────────────────────────────────────
# VALID AWS REGIONS
# ─────────────────────────────────────────────────────────────

AWSRegion = Literal[
    # United States
    "us-east-1",       # N. Virginia
    "us-east-2",       # Ohio
    "us-west-1",       # N. California
    "us-west-2",       # Oregon
    # Asia Pacific
    "ap-south-1",      # Mumbai
    "ap-northeast-1",  # Tokyo
    "ap-northeast-2",  # Seoul
    "ap-northeast-3",  # Osaka
    "ap-southeast-1",  # Singapore
    "ap-southeast-2",  # Sydney
    # Canada
    "ca-central-1",    # Central
    # Europe
    "eu-central-1",    # Frankfurt
    "eu-west-1",       # Ireland
    "eu-west-2",       # London
    "eu-west-3",       # Paris
    "eu-north-1",      # Stockholm
    # South America
    "sa-east-1",       # São Paulo
]


# ─────────────────────────────────────────────────────────────
# REGISTRY NAMES BY PROVIDER
# ─────────────────────────────────────────────────────────────
# Credential validation below keys off these sets. A name in none of them is
# treated as AWS/Bedrock, so every new non-Bedrock model must be added here.

GEMINI_MODEL_NAMES = frozenset({
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
})


GROQ_MODEL_NAMES = frozenset({
    "gpt-oss-120b",
    "gpt-oss-20b",
    "qwen-3.6-27b",
})


# Anthropic-API model names. Listed explicitly because "claude" alone doesn't
# identify them: claude-haiku-4-5 here is served by Bedrock.
ANTHROPIC_MODEL_NAMES = frozenset({
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
})


# ─────────────────────────────────────────────────────────────
# REQUEST MODEL
# ─────────────────────────────────────────────────────────────

class LLMRequest(BaseModel):
    llm_name: str
    region_name: Optional[AWSRegion] = None    # only for AWS/Bedrock models
    system_prompt: str
    user_prompt: str
    context: str | None = None
    temperature: float
    pydantic_model: Type[BaseModel] | None = None
    max_tokens: int
    # SecretStr: prevents credentials leaking into repr(), logs, or
    # model_dump()/model_dump_json() output by accident. Call
    # .get_secret_value() at the point of use (inside a provider handler).
    aws_access_key_id: Optional[str] = None    # only for AWS/Bedrock models
    aws_secret_access_key: Optional[SecretStr] = None  # only for AWS/Bedrock models
    google_api_key: Optional[SecretStr] = None       # only for Gemini models
    groq_api_key: Optional[SecretStr] = None         # only for Groq models
    anthropic_api_key: Optional[SecretStr] = None    # only for Anthropic-API models
    repo_name: str
    llm_identifier: str
    tools: Optional[List[Any]] = None
    max_iterations: Optional[int] = None
    # How hard the model works on the answer. Only the Anthropic-API models use it;
    # left out, nothing is sent and the model applies its own default.
    effort: Optional[Literal["low", "medium", "high", "xhigh", "max"]] = None
    # Image URLs or base64 data URIs (e.g. "data:image/jpeg;base64,...") for
    # vision-capable models. Ignored by models that don't support vision.
    images: Optional[List[str]] = None

    model_config = {"arbitrary_types_allowed": True}

    # Only validate fields that are always required and always strings
    @field_validator("llm_name", "system_prompt", "user_prompt",
                     "repo_name", "llm_identifier")
    @classmethod
    def validate_non_empty_strings(cls, v: str, info: Any) -> str:
        if not v or not v.strip():
            raise ValueError(f"{info.field_name!r} must be a non-empty string")
        return v.strip()

    # Validate optional string fields only when provided
    @field_validator("aws_access_key_id")
    @classmethod
    def validate_optional_strings(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is not None and not v.strip():
            raise ValueError(f"{info.field_name!r} must not be an empty string if provided")
        return v.strip() if v else None

    # Same emptiness check, but for the SecretStr credential fields.
    @field_validator("aws_secret_access_key", "google_api_key", "groq_api_key",
                     "anthropic_api_key")
    @classmethod
    def validate_optional_secrets(cls, v: Optional[SecretStr], info: Any) -> Optional[SecretStr]:
        if v is not None and not v.get_secret_value().strip():
            raise ValueError(f"{info.field_name!r} must not be an empty string if provided")
        return v

    @field_validator("images")
    @classmethod
    def validate_images(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return v
        if not v:
            raise ValueError("images must not be an empty list if provided")
        if any(not img or not img.strip() for img in v):
            raise ValueError("images must not contain empty strings")
        return v

    # Sanity bounds only — these are NOT the real per-model limits.
    # Router.get_response() enforces the actual per-llm_name bounds from
    # llm_verse_avneesh.limits once llm_name is known, since a single
    # global range doesn't reflect what any given model actually accepts.
    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError(f"temperature must be non-negative, got {v}")
        return v

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"max_tokens must be a positive integer, got {v}")
        return v

    @field_validator("max_iterations")
    @classmethod
    def validate_max_iterations(cls, v: Optional[int]) -> Optional[int]:
        if v is None:
            return v
        if v <= 0:
            raise ValueError(f"max_iterations must be a positive integer, got {v}")
        if v > 50:
            raise ValueError(f"max_iterations exceeds upper limit of 50, got {v}")
        return v

    @field_validator("context")
    @classmethod
    def validate_context(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def validate_pydantic_model_is_basemodel(self) -> "LLMRequest":
        if self.pydantic_model is not None:
            if not (isinstance(self.pydantic_model, type) and
                    issubclass(self.pydantic_model, BaseModel)):
                raise ValueError(
                    f"pydantic_model must be a BaseModel class, "
                    f"got {type(self.pydantic_model)}"
                )
            if self.pydantic_model.__name__.startswith("_"):
                raise ValueError(
                    f"pydantic_model class name {self.pydantic_model.__name__!r} "
                    f"starts with an underscore. Some Bedrock models (Nova in "
                    f"particular) strip a leading underscore from tool names in "
                    f"their own response, while langchain registers the tool "
                    f"under the literal class name — the mismatch then fails "
                    f"structured-output parsing at call time with a confusing "
                    f"'unknown tool' error. Rename the class without a leading "
                    f"underscore (e.g. 'ExtractionBatch', not '_ExtractionBatch')."
                )
        return self

    @model_validator(mode="after")
    def validate_provider_credentials(self) -> "LLMRequest":
        """Ensure the right credentials are present for the chosen provider."""
        is_gemini = self.llm_name in GEMINI_MODEL_NAMES
        is_groq = self.llm_name in GROQ_MODEL_NAMES
        is_anthropic = self.llm_name in ANTHROPIC_MODEL_NAMES

        if is_gemini:
            if not self.google_api_key:
                raise ValueError(
                    "google_api_key is required for Gemini models"
                )
        elif is_groq:
            if not self.groq_api_key:
                raise ValueError(
                    "groq_api_key is required for Groq models"
                )
        elif is_anthropic:
            if not self.anthropic_api_key:
                raise ValueError(
                    "anthropic_api_key is required for Anthropic models"
                )
        else:
            if not self.aws_access_key_id or not self.aws_secret_access_key:
                raise ValueError(
                    "aws_access_key_id and aws_secret_access_key are required for AWS/Bedrock models"
                )
            if not self.region_name:
                raise ValueError(
                    "region_name is required for AWS/Bedrock models"
                )
        return self


# ─────────────────────────────────────────────────────────────
# EMBEDDING REQUEST
# ─────────────────────────────────────────────────────────────
# Deliberately separate from LLMRequest rather than reusing it with a bunch
# of ignored fields: embeddings take text in, a vector out — no
# system_prompt, temperature, pydantic_model, tools, or images.

class EmbeddingRequest(BaseModel):
    llm_name: str
    text: str
    # Provider-specific default if omitted (e.g. Titan Embed V2 defaults to
    # 1024) — validated for sign here, not against any specific model's
    # supported set, since that varies per provider.
    dimensions: Optional[int] = None
    region_name: Optional[AWSRegion] = None      # optional: only AWS/Bedrock is registered so far
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[SecretStr] = None
    repo_name: str
    llm_identifier: str

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("llm_name", "repo_name", "llm_identifier")
    @classmethod
    def validate_non_empty_strings(cls, v: str, info: Any) -> str:
        if not v or not v.strip():
            raise ValueError(f"{info.field_name!r} must be a non-empty string")
        return v.strip()

    @field_validator("text")
    @classmethod
    def validate_text_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("'text' must be a non-empty string")
        return v

    @field_validator("dimensions")
    @classmethod
    def validate_dimensions(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError(f"dimensions must be a positive integer, got {v}")
        return v

    @field_validator("aws_access_key_id")
    @classmethod
    def validate_optional_strings(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not v.strip():
            raise ValueError("'aws_access_key_id' must not be an empty string if provided")
        return v.strip() if v else None

    @field_validator("aws_secret_access_key")
    @classmethod
    def validate_optional_secrets(cls, v: Optional[SecretStr]) -> Optional[SecretStr]:
        if v is not None and not v.get_secret_value().strip():
            raise ValueError("'aws_secret_access_key' must not be an empty string if provided")
        return v

    @model_validator(mode="after")
    def validate_provider_credentials(self) -> "EmbeddingRequest":
        # Only Bedrock embedding models are registered right now (see
        # providers/bedrock/amazon/amazon_titan_embed_v2.py) — add
        # provider-specific branches here the same way LLMRequest does for
        # Gemini/Groq, once another embedding provider is actually registered.
        if not self.aws_access_key_id or not self.aws_secret_access_key:
            raise ValueError(
                "aws_access_key_id and aws_secret_access_key are required for AWS/Bedrock embedding models"
            )
        if not self.region_name:
            raise ValueError("region_name is required for AWS/Bedrock embedding models")
        return self

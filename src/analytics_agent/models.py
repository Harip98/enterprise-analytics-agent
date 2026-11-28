"""Explicitly enabled provider integrations; no network calls on import."""

from typing import Any, cast

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from analytics_agent.settings import Settings


def chat_model(settings: Settings) -> BaseChatModel:
    if not settings.enable_inference:
        raise ValueError(
            "Set EAA_ENABLE_INFERENCE=true only when ready to use the configured model"
        )
    provider = {"gemini": "google_genai", "openai": "openai", "ollama": "ollama"}[settings.provider]
    options: dict[str, Any] = {
        "temperature": 0,
        "max_retries": 0,
        "max_tokens": settings.max_output_tokens,
    }
    if provider == "ollama":
        options = {
            "temperature": 0,
            "base_url": settings.ollama_url,
            "client_kwargs": {"timeout": settings.model_timeout},
            "num_predict": settings.max_output_tokens,
            "reasoning": settings.ollama_reasoning,
            "num_ctx": settings.ollama_context_tokens,
        }
        if settings.ollama_num_gpu is not None:
            options["num_gpu"] = settings.ollama_num_gpu
    else:
        options["timeout"] = settings.model_timeout
        key = settings.model_api_key
        if key is None:
            raise ValueError("EAA_MODEL_API_KEY is required for hosted providers")
        options["api_key"] = key.get_secret_value()
    return cast(BaseChatModel, init_chat_model(settings.model, model_provider=provider, **options))


def embedding_model(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "fixture":
        from analytics_agent.fixtures import KeywordEmbeddings

        return KeywordEmbeddings()
    if not settings.enable_inference:
        raise ValueError("Embedding inference is disabled")
    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_url,
            num_gpu=settings.embedding_num_gpu,
            client_kwargs={"timeout": settings.model_timeout},
        )
    if settings.embedding_api_key is None:
        raise ValueError("EAA_EMBEDDING_API_KEY is required")
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            max_retries=0,
            timeout=settings.model_timeout,
        )
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, api_key=settings.embedding_api_key
    )

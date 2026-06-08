"""LiteLLM router: defines provider priority, fallbacks, and retry on 429.

Order of attempts when a request comes in:
  1. Gemini key 1
  2. Gemini key 2
  3. OpenRouter (Gemini Flash)
  4. NVIDIA NIM (Llama 3.1 70B)
  5. Ollama (local llama3.1)

LiteLLM handles OpenAI-compatible format translation, retries, and fallback
when a provider returns 429 / 5xx.
"""

from litellm import Router

from config import settings

router = Router(
    model_list=[
        {
            "model_name": "smart-model",
            "litellm_params": {
                "model": "gemini/gemini-1.5-flash",
                "api_key": settings.gemini_key_1,
            },
            "tpm": 1_000_000,  # tokens per minute limit
        },
        {
            "model_name": "smart-model",
            "litellm_params": {
                "model": "gemini/gemini-1.5-flash",
                "api_key": settings.gemini_key_2,
            },
            "tpm": 1_000_000,
        },
        {
            "model_name": "smart-model",
            "litellm_params": {
                "model": "openrouter/google/gemini-flash-1.5",
                "api_key": settings.openrouter_key,
            },
        },
        {
            "model_name": "smart-model",
            "litellm_params": {
                "model": "nvidia_nim/meta/llama-3.1-70b-instruct",
                "api_key": settings.nvidia_key,
            },
        },
        {
            "model_name": "smart-model",
            "litellm_params": {
                "model": "ollama/llama3.1",
                "api_base": settings.ollama_base_url,
            },
        },
    ],
    # auto-fallback if a provider throws 429 or 5xx
    fallbacks=[{"smart-model": ["smart-model"]}],
    retry_after=1,
    num_retries=3,
    routing_strategy="least-busy",
)

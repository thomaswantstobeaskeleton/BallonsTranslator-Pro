import pytest

from modules.translators.trans_llm_api import LLM_API_Translator
from utils.llm_provider import normalize_model_name, resolve_endpoint


@pytest.mark.parametrize("provider, prefix, model, endpoint", [
    ("Ollama", "OLL", "gemma3:4b", "http://localhost:11434/v1"),
    ("Ollama", "OLL", "gemma3:12b", "http://localhost:11434/v1"),
    ("Ollama", "OLL", "qwen2.5:7b", "http://localhost:11434/v1"),
    ("OpenRouter", "OpenRouter", "google/gemma-3-27b-it", "https://openrouter.ai/api/v1"),
    ("OpenRouter", "OpenRouter", "qwen/qwen3-235b-a22b-2507", "https://openrouter.ai/api/v1"),
])
def test_local_and_hosted_translation_presets(provider, prefix, model, endpoint):
    tr = LLM_API_Translator("日本語", "English")
    selection = f"{prefix}: {model}"
    assert selection in tr.params["model"]["options"]
    tr.updateParam("model", selection)
    assert tr._effective_provider_for_model() == provider
    assert normalize_model_name(tr.model, tr.override_model) == model
    assert resolve_endpoint(provider, tr.endpoint) == endpoint

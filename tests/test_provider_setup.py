from utils.provider_setup import check_provider_connection, provider_endpoint_preset


def test_provider_endpoint_preset_for_ollama():
    assert provider_endpoint_preset('Ollama').startswith('http://localhost:11434')


def test_provider_connection_success_parses_model_count():
    def fake_fetch(url, headers, timeout):
        return 200, '{"data":[{"id":"a"},{"id":"b"}]}'
    rst = check_provider_connection('OpenAI', 'https://api.openai.com/v1', api_key='sk-test', fetcher=fake_fetch)
    assert rst.ok is True
    assert '2 model' in rst.detail


def test_provider_connection_failure_status():
    def fake_fetch(url, headers, timeout):
        return 401, '{}'
    rst = check_provider_connection('OpenRouter', 'https://openrouter.ai/api/v1', api_key='bad', fetcher=fake_fetch)
    assert rst.ok is False
    assert rst.status_code == 401


def test_check_uses_provider_api_base_once_and_preserves_proxy_prefix():
    for provider, base, expected in [
        ("OpenAI", "", "https://api.openai.com/v1/models"),
        ("Google", "", "https://generativelanguage.googleapis.com/v1beta/openai/models"),
        ("OpenRouter", "", "https://openrouter.ai/api/v1/models"),
        ("LLM Studio", "", "http://localhost:1234/v1/models"),
        ("Ollama", "", "http://localhost:11434/api/tags"),
        ("Ollama", "http://localhost:11434/proxy/v1/", "http://localhost:11434/proxy/api/tags"),
        ("OpenAI", "https://example.test", "https://example.test/v1/models"),
    ]:
        requests = []

        def record(url, headers, timeout):
            requests.append((url, headers))
            return 200, '{"models":[]}'

        result = check_provider_connection(provider, base, "test-key", fetcher=record)
        assert result.ok and len(requests) == 1
        assert requests[0][0] == expected
        assert ("Authorization" in requests[0][1]) == (provider not in ("Ollama", "LLM Studio"))

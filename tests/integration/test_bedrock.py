"""Exercise the optional LiteLLM transport without sending requests to AWS."""

import json
from urllib.parse import unquote

import pytest

from alphaevo.core.config import ConfigManager
from alphaevo.core.llm import LLMClient


@pytest.mark.parametrize("bearer", [True, False])
def test_bedrock_config_to_http(monkeypatch, tmp_path, bearer):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    for key in (
        "AWS_PROFILE",
        "AWS_SESSION_TOKEN",
        "BEDROCK_MANTLE_API_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
        "BEDROCK_MANTLE_REGION",
        "BEDROCK_MANTLE_API_BASE",
    ):
        monkeypatch.delenv(key, raising=False)
    if bearer:
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bearer")
    monkeypatch.setenv("ALPHAEVO_LLM_MODEL", "bedrock/converse/us.amazon.nova-lite-v1:0")
    monkeypatch.setenv("ALPHAEVO_LLM_REFLECT_MODEL", "bedrock_mantle/openai.gpt-oss-20b")
    monkeypatch.setenv("ALPHAEVO_API_KEY", "unrelated-key")
    monkeypatch.setenv("ALPHAEVO_LLM_BASE_URL", "https://gateway.example/v1")

    pytest.importorskip("litellm.llms.bedrock_mantle")
    httpx = pytest.importorskip("httpx")
    requests = []

    def send(_client, request, **_kwargs):
        requests.append(request)
        text = '{"ok": true}'
        if request.url.path.endswith("/converse"):
            data = {
                "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 4, "totalTokens": 9},
            }
        else:
            data = {
                "model": "openai.gpt-oss-20b",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                        "index": 0,
                    }
                ],
            }
        return httpx.Response(200, request=request, json=data)

    monkeypatch.setattr(httpx.Client, "send", send)
    manager = ConfigManager()
    config = manager.load()
    manager.save_user_config(config)
    assert "test-bearer" not in manager.USER_CONFIG_FILE.read_text()
    monkeypatch.delenv("ALPHAEVO_LLM_MODEL")
    monkeypatch.delenv("ALPHAEVO_LLM_REFLECT_MODEL")
    client = LLMClient.from_config(manager.load())
    messages = [{"role": "user", "content": "Return JSON"}]
    assert client.chat_json(messages) == client.reflect_json(messages) == {"ok": True}
    runtime, mantle = requests
    assert unquote(str(runtime.url)) == (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.amazon.nova-lite-v1:0/converse"
    )
    assert str(mantle.url) == "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions"
    assert json.loads(mantle.content)["model"] == "openai.gpt-oss-20b"
    for request in requests:
        auth = request.headers["authorization"]
        if bearer:
            assert auth == "Bearer test-bearer"
        else:
            assert auth.startswith("AWS4-HMAC-SHA256 Credential=test-access-key/")

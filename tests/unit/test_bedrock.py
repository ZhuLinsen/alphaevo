"""Bedrock uses AWS credentials only for explicitly selected LiteLLM routes."""

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphaevo.cli.commands.rsi import _build_council
from alphaevo.cli.main import app
from alphaevo.core.config import AppConfig, ConfigManager, LLMConfig
from alphaevo.core.llm import LLMClient
from alphaevo.models.execution import EvaluationReport
from alphaevo.rsi.co_steer import BlindSpotCluster, BlindSpotMiner
from alphaevo.rsi.council import infer_model_family
from alphaevo.strategy.dsl.parser import StrategyParser
from alphaevo.web.server import AlphaEvoWebService

NOVA = "bedrock/converse/us.amazon.nova-lite-v1:0"
LLAMA = "bedrock/converse/us.meta.llama3-3-70b-instruct-v1:0"
MANTLE = "bedrock_mantle/openai.gpt-oss-20b"


@pytest.fixture(autouse=True)
def aws_only(monkeypatch, tmp_path):
    monkeypatch.setattr(ConfigManager, "PROJECT_ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("ALPHAEVO_API_KEY", raising=False)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bedrock-token")


def test_mixed_providers_resolve_credentials_per_call(monkeypatch):
    gateway = "openai/bedrock/us.amazon.nova-lite-v1:0"
    config = LLMConfig(model=gateway, base_url="https://gateway.example/v1", reflect_model=NOVA)
    client = LLMClient(config, api_key="gateway-key")
    sdk = Mock()
    sdk.completion.return_value.choices = [Mock(message=Mock(content="ok"))]
    monkeypatch.setattr(client, "_ensure_litellm", lambda: sdk)
    messages = [{"role": "user", "content": "test"}]
    client.chat(messages)
    client.reflect(messages)
    client.chat(messages, model=MANTLE)
    client.chat(messages)

    calls = [call.kwargs for call in sdk.completion.call_args_list]
    assert [call["model"] for call in calls] == [gateway, NOVA, MANTLE, gateway]
    for call in calls[1:3]:
        assert "api_key" not in call and "api_base" not in call
    for call in (calls[0], calls[-1]):
        assert call["api_key"] == "gateway-key"
        assert call["api_base"] == config.base_url
    assert LLMClient.for_optional_model(gateway, None) is None


def test_council_fallback_stays_on_the_authorized_model(monkeypatch):
    monkeypatch.setenv("ALPHAEVO_LLM_REFLECT_MODEL", MANTLE)
    proposer = LLMClient.for_optional_model(NOVA, "other-provider-key")
    assert proposer and proposer.reflect_model == NOVA and proposer.api_key is None
    other = LLMClient.for_optional_model("openai/gpt-4o", "other-provider-key")
    assert other and other.reflect_model == "openai/gpt-4o"
    assert other.api_key == "other-provider-key"


def test_council_uses_model_families_and_aws_auth():
    council = _build_council(method="llm", proposer_model=NOVA, prosecutor_model=LLAMA)
    proposer, prosecutor = council.config.proposer, council.config.prosecutor
    assert (proposer.family, prosecutor.family) == ("amazon", "meta")
    assert infer_model_family("ollama/mistral") == "mistral"
    assert infer_model_family("bedrock_mantle/meta.llama3-3-70b-instruct") == "meta"
    with pytest.raises(ValueError, match="proposer_family"):
        _build_council(
            method="llm", proposer_model=NOVA, prosecutor_model="bedrock/amazon.nova-pro-v1:0"
        )

    strategy = StrategyParser().parse_file(Path("strategies/builtin/rsi_reversion.yaml"))
    report = EvaluationReport(strategy_id=strategy.meta.id)
    proposal = {
        "changes": [{"change_type": "change_logic", "target": "entry.logic", "to_value": "or"}]
    }
    with patch.object(LLMClient, "chat_json", return_value=proposal) as chat:
        result = council._try_litellm_proposer(strategy, report, proposer)
        assert result and result.proposer_model == NOVA
        chat.return_value = {"veto": True, "reason": "too sparse"}
        assert council._try_litellm_prosecutor(strategy, report, result.changes, prosecutor) == [
            "too sparse"
        ]
        assert [call.kwargs["model"] for call in chat.call_args_list] == [NOVA, LLAMA]
        chat.return_value = {"veto": False}
        assert not council._try_litellm_prosecutor(strategy, report, [], prosecutor)
        chat.return_value = {}
        assert council._try_litellm_prosecutor(strategy, report, [], prosecutor)
        chat.side_effect = RuntimeError("sensitive detail")
        errors = council._try_litellm_prosecutor(strategy, report, [], prosecutor)
        assert errors and "sensitive detail" not in str(errors)


def test_arena_selects_bedrock_for_council_and_l2(monkeypatch):
    monkeypatch.setenv("ALPHAEVO_LLM_MODEL", MANTLE)
    with patch("alphaevo.arena.ArenaRunner", side_effect=SystemExit(0)) as runner:
        result = CliRunner().invoke(app, ["arena", "run", "--rounds", "1"])
    assert result.exit_code == 0, result.output
    args = runner.call_args.kwargs
    assert args["council"].config.proposer.model == args["l2_llm_model"] == MANTLE
    assert args["l2_api_key"] is None

    cluster = BlindSpotCluster(
        cluster_id="zero_signal_lockout", severity="high", evidence="none", suggested_action="relax"
    )
    miner = BlindSpotMiner(llm_model=args["l2_llm_model"])
    with patch.object(LLMClient, "chat_json", return_value={"factors": []}) as chat:
        miner._try_llm_synthesize(cluster, set(), pd.DataFrame())
        chat.assert_called_once()


def test_web_requires_operator_selected_bedrock_role():
    config = AppConfig()
    config.rsi.proposer_model = NOVA
    web = AlphaEvoWebService(config)
    with pytest.raises(ValueError, match="prosecutor"):
        web.run_rsi(prosecutor_model=NOVA, api_key="session-key")
    with pytest.raises(ValueError, match="proposer"):
        web.run_rsi(proposer_model=MANTLE)
    assert web._build_council(NOVA, None, None).config.proposer.model == NOVA

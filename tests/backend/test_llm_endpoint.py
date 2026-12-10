import pytest

from backend.graph import build_model, gateway_model, llm_endpoint
from tests.conftest import ENDPOINT, env_settings, fake_settings


@pytest.mark.parametrize(
    "name, model",
    [
        ("datarobot/anthropic/claude-sonnet-4-6", "anthropic/claude-sonnet-4-6"),
        ("anthropic/claude-sonnet-4-6", "anthropic/claude-sonnet-4-6"),
    ],
)
def test_gateway_model(name, model):
    assert gateway_model(name) == model


def settings(**overrides):
    return fake_settings(**{"llm_workload_id": None, "llm_base_url": None, **overrides})


def test_gateway_by_default():
    endpoint = llm_endpoint(settings(llm_model="datarobot/anthropic/claude-haiku-4-5"))
    assert endpoint.base_url == f"{ENDPOINT}/genai/llmgw"
    assert endpoint.model == "anthropic/claude-haiku-4-5"
    assert endpoint.gateway


def test_workload():
    endpoint = llm_endpoint(settings(llm_workload_id="wl-1", llm_model="meta/llama-3.1-8b-instruct"))
    assert endpoint.base_url == f"{ENDPOINT}/endpoints/workloads/wl-1/v1"
    assert endpoint.model == "meta/llama-3.1-8b-instruct"
    assert not endpoint.gateway


def test_workload_model_name_is_not_rewritten():
    # gateway_model's prefix stripping is for the gateway only; a workload gets the name as set.
    endpoint = llm_endpoint(settings(llm_workload_id="wl-1", llm_model="datarobot/my-llm"))
    assert endpoint.model == "datarobot/my-llm"


def test_base_url_wins_over_workload():
    endpoint = llm_endpoint(
        settings(llm_base_url="https://enclave.example/api/v2/endpoints/workloads/wl-1/v1/", llm_workload_id="wl-2")
    )
    assert endpoint.base_url == "https://enclave.example/api/v2/endpoints/workloads/wl-1/v1"
    assert not endpoint.gateway


def test_env_vars(monkeypatch):
    monkeypatch.setenv("LLM_WORKLOAD_ID", "wl-9")
    monkeypatch.setenv("LLM_BASE_URL", "")
    assert llm_endpoint(env_settings()).base_url == f"{ENDPOINT}/endpoints/workloads/wl-9/v1"


def test_build_model_uses_endpoint():
    model = build_model(settings(llm_workload_id="wl-1", llm_model="my-llm"))
    assert model.model_name == "my-llm"
    assert model.openai_api_base == f"{ENDPOINT}/endpoints/workloads/wl-1/v1"

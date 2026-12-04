import json
from pathlib import Path

import pytest
import yaml

from songe import agents
from songe.agents.aider import Aider
from songe.agents.continue_ import Continue, folder


def _aider_home(tmp_path, monkeypatch):
    monkeypatch.delenv("AIDER_MODEL", raising=False)
    home = tmp_path / "home"
    (home / ".aider").mkdir(parents=True, exist_ok=True)
    return home


def _continue_home(tmp_path, monkeypatch, raw=None):
    monkeypatch.delenv("CONTINUE_GLOBAL_DIR", raising=False)
    home = tmp_path / "home"
    (home / ".continue").mkdir(parents=True, exist_ok=True)
    path = home / ".continue/config.yaml"
    if raw is not None:
        path.write_bytes(raw)
    return home, path


@pytest.mark.parametrize("env_value", ["", "   "])
def test_aider_empty_env_falls_back_to_conf_yml(tmp_path, monkeypatch, env_value):
    home = _aider_home(tmp_path, monkeypatch)
    (home / ".aider.conf.yml").write_text("model: openai/songe/qwen\n", encoding="utf-8")
    monkeypatch.setenv("AIDER_MODEL", env_value)

    assert agents.routing(home) == {"aider": True}
    adapter = Aider()
    assert "goes to OpenAI" in (adapter.after_uninstall(home) or "")


def test_aider_on_songe_trims_model_whitespace(tmp_path, monkeypatch):
    home = _aider_home(tmp_path, monkeypatch)
    monkeypatch.setenv("AIDER_MODEL", "  openai/songe/qwen  ")
    assert agents.routing(home) == {"aider": True}

    monkeypatch.delenv("AIDER_MODEL", raising=False)
    (home / ".aider.conf.yml").write_text("model: '  openai/songe/qwen  '\n", encoding="utf-8")
    assert agents.routing(home) == {"aider": True}


def test_aider_configure_recovers_from_non_dict_extra_params_and_metadata_entry(
    tmp_path, config, monkeypatch
):
    home = _aider_home(tmp_path, monkeypatch)
    model_key = f"openai/{config.public_model}"
    settings = home / ".aider.model.settings.yml"
    metadata = home / ".aider.model.metadata.json"
    settings.write_text(
        f"- name: {model_key}\n  extra_params: invalid\n",
        encoding="utf-8",
    )
    metadata.write_text(json.dumps({model_key: "corrupt"}), encoding="utf-8")

    changes = agents.proposed(config, home)
    by_path = {path: result for path, _, result, _ in changes}
    assert settings in by_path
    assert metadata in by_path

    parsed_settings = yaml.safe_load(by_path[settings].decode("utf-8"))
    assert parsed_settings == [
        {
            "name": model_key,
            "extra_params": {
                "api_base": f"http://127.0.0.1:{config.port}/v1",
                "api_key": "local",
            },
        }
    ]
    parsed_metadata = json.loads(by_path[metadata].decode("utf-8"))
    assert parsed_metadata[model_key]["litellm_provider"] == "openai"
    assert parsed_metadata[model_key]["max_input_tokens"] == config.context_window


@pytest.mark.parametrize(
    "data",
    [
        {"openai/songe/qwen": {"name": "openai/songe/qwen", "extra_params": "invalid"}},
        {"openai/songe/qwen": {"name": "openai/songe/qwen", "extra_params": ["a", "b"]}},
        {"openai/songe/qwen": "not-a-dict"},
        {"openai/songe/qwen": None},
    ],
)
def test_aider_status_handles_non_dict_entry_or_extra_params(tmp_path, config, data):
    settings = tmp_path / ".aider.model.settings.yml"
    assert Aider().status(settings, data, config) == "differs"


def test_continue_folder_ignores_whitespace_env_and_expands_tilde(tmp_path, config, monkeypatch):
    home, path = _continue_home(
        tmp_path,
        monkeypatch,
        raw=b"name: Main Config\nversion: 1.0.0\nschema: v1\nmodels: []\n",
    )
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", "   ")
    assert folder(home) == home / ".continue"
    assert [p for p, *_ in agents.proposed(config, home)] == [path]

    custom = home / "custom-continue"
    custom.mkdir()
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", "~/custom-continue")
    assert folder(home) == custom.absolute()
    assert [p for p, *_ in agents.proposed(config, home)] == [custom.absolute() / "config.yaml"]
    assert isinstance(agents.adapter_for("~/custom-continue/config.yaml"), Continue)


def test_continue_handles_relative_global_dir_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    custom = tmp_path / "rel-continue"
    custom.mkdir()
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", "rel-continue")

    assert isinstance(agents.adapter_for(Path("rel-continue/config.yaml")), Continue)
    assert isinstance(agents.adapter_for(custom / "config.yaml"), Continue)


def test_continue_configure_recovers_from_non_dict_completion_options_and_models(
    tmp_path, config, monkeypatch
):
    raw = (
        f"name: Main Config\nversion: 1.0.0\nschema: v1\nmodels:\n"
        f"- name: {config.public_model}\n"
        f"  provider: openai\n"
        f"  model: {config.public_model}\n"
        f"  apiBase: http://127.0.0.1:{config.port}/v1\n"
        f"  defaultCompletionOptions: invalid\n"
    ).encode("utf-8")
    home, path = _continue_home(tmp_path, monkeypatch, raw=raw)

    changes = agents.proposed(config, home)
    assert len(changes) == 1
    parsed = yaml.safe_load(changes[0][2].decode("utf-8"))
    assert parsed["models"][0]["defaultCompletionOptions"] == {
        "contextLength": config.context_window,
        "maxTokens": min(4096, config.context_window * 3 // 10),
    }

    adapter = Continue()
    recovered_models = adapter.configure(path, {"models": "not-a-dict"}, config)
    assert recovered_models["models"][config.public_model]["capabilities"] == ["tool_use"]
    recovered_entry = adapter.configure(path, {"models": {config.public_model: "bad"}}, config)
    assert recovered_entry["models"][config.public_model]["capabilities"] == ["tool_use"]


def test_continue_restored_and_status_handle_non_dict_shapes(tmp_path, config):
    adapter = Continue()
    path = tmp_path / ".continue/config.yaml"

    restored = adapter.restored(
        path,
        {"models": {config.public_model: {"roles": ["chat"]}}},
        {"models": 123},
    )
    assert config.public_model not in restored["models"]

    assert adapter.status(path, {"models": {config.public_model: None}}, config) == "differs"
    assert adapter.status(path, {"models": {config.public_model: "bad"}}, config) == "differs"


def test_continue_on_songe_reads_commented_and_uses_config_and_ignores_blank_chat(
    tmp_path, config, monkeypatch
):
    commented = (
        f"# user comment\nname: Main Config\nversion: 1.0.0\nschema: v1\nmodels:\n"
        f"- name: {config.public_model}\n"
        f"  provider: openai\n"
        f"  model: {config.public_model}\n"
        f"  apiBase: http://127.0.0.1:{config.port}/v1\n"
        f"- uses: anthropic/claude-sonnet\n"
    ).encode("utf-8")
    home, _ = _continue_home(tmp_path, monkeypatch, raw=commented)
    assert agents.routing(home) == {"continue": True}

    picked = home / ".continue/index/globalContext.json"
    picked.parent.mkdir(parents=True)
    picked.write_text(
        json.dumps({"selectedModelsByProfileId": {"local": {"chat": "   "}}}),
        encoding="utf-8",
    )
    assert agents.routing(home) == {"continue": True}

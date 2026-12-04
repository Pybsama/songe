import json

import pytest

from songe.agents.opencode import OpenCode, configure, local_model
from songe.agents.pi import Pi


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8080/v1", True),
        ("http://LOCALHOST:11434/v1", True),
        ("http://[::1]:8080/v1", True),
        ("127.0.0.1:8080/v1", True),
        ("https://localhost.example.com/v1", False),
        ("https://api.example.com/127.0.0.1/v1", False),
        ("https://proxy.example.com/v1?origin=localhost", False),
        ("http://localhost@remote.example.com/v1", False),
        ("http://[::1", False),
    ],
)
def test_opencode_local_model_checks_parsed_hostname(url, expected):
    data = {"provider": {"mine": {"options": {"baseURL": url}}}}
    assert local_model(data, "mine/qwen3.5-4b") is expected


def test_opencode_configure_leaves_cloud_url_containing_localhost_substring(config):
    config.exposed_models = ["Qwen3.5-4B-MLX-4bit"]
    config.public_model = "songe/Qwen3.5-4B-MLX-4bit"
    cloud = {
        "model": "gateway/qwen3.5-4b",
        "provider": {
            "gateway": {"options": {"baseURL": "https://localhost.example.com/v1"}}
        },
    }
    assert configure(cloud, config)["model"] == "gateway/qwen3.5-4b"


def test_opencode_local_model_tolerates_non_dict_provider_shapes():
    assert local_model({"providers": ["bad"]}, "mine/model") is False
    assert local_model({"provider": {"mine": None}}, "mine/model") is False
    assert local_model({"provider": {"mine": {"options": "bad"}}}, "mine/model") is False


def test_empty_env_vars_fall_back_to_home_defaults(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    monkeypatch.setenv("XDG_STATE_HOME", "   ")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "")

    assert OpenCode.folder(home) == home / ".config/opencode"
    assert Pi.folder(home) == home / ".pi/agent"

    # Verify OpenCode.binding reads state from home/.local/state when XDG_STATE_HOME is blank.
    oc_dir = home / ".config/opencode"
    oc_dir.mkdir(parents=True)
    (oc_dir / "opencode.json").write_text(
        json.dumps(
            {
                "model": "other/old",
                "provider": {"songe": {"options": {"baseURL": "http://127.0.0.1:7613/v1/"}}},
            }
        ),
        encoding="utf-8",
    )
    state_file = home / ".local/state/opencode/model.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(
        json.dumps({"recent": [{"providerID": "songe", "modelID": "qwen3"}]}),
        encoding="utf-8",
    )
    assert OpenCode().binding(home) == ("qwen3", "http://127.0.0.1:7613/v1")


def test_opencode_and_pi_status_and_owns_handle_null_or_non_dict_entries(tmp_path, config):
    oc = OpenCode()
    pi = Pi()
    dummy = tmp_path / "cfg.json"

    assert oc.owns(dummy, {"providers": ["not-a-dict"]}) is False
    assert oc.status(dummy, {"providers": {"songe": None}}, config) == "missing"
    assert oc.status(dummy, {"providers": {"songe": "invalid"}}, config) == "differs"
    assert (
        oc.status(
            dummy,
            {
                "providers": {
                    "songe": {
                        "settings": None,
                        "options": {"baseURL": f"http://127.0.0.1:{config.port}/v1"},
                    }
                }
            },
            config,
        )
        == "configured"
    )
    assert (
        oc.status(
            dummy,
            {
                "providers": {},
                "provider": {
                    "songe": {
                        "options": {"baseURL": f"http://127.0.0.1:{config.port}/v1"}
                    }
                },
            },
            config,
        )
        == "configured"
    )

    assert pi.owns(dummy, {"providers": ["not-a-dict"]}) is False
    assert pi.status(dummy, {"providers": {"songe": None}}, config) == "missing"
    assert pi.status(dummy, {"providers": {"songe": "invalid"}}, config) == "differs"


def test_opencode_and_pi_binding_handle_malformed_recent_and_null_baseurl(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))

    oc_dir = tmp_path / "cfg/opencode"
    oc_dir.mkdir(parents=True)
    (oc_dir / "opencode.json").write_text(
        json.dumps(
            {
                "model": "songe/qwen3",
                "provider": {"songe": {"options": {"baseURL": None}}},
            }
        ),
        encoding="utf-8",
    )
    state_file = tmp_path / "state/opencode/model.json"
    state_file.parent.mkdir(parents=True)
    # A dict value for "recent" previously raised KeyError(0) instead of being ignored.
    state_file.write_text(json.dumps({"recent": {"bad": True}}), encoding="utf-8")
    assert OpenCode().binding(home) == ("qwen3", "")

    pi_dir = tmp_path / "pi"
    pi_dir.mkdir(parents=True)
    (pi_dir / "settings.json").write_text(
        json.dumps({"defaultProvider": "songe", "defaultModel": "qwen3"}),
        encoding="utf-8",
    )
    (pi_dir / "models.json").write_text(
        json.dumps({"providers": {"songe": {"baseUrl": None}}}),
        encoding="utf-8",
    )
    assert Pi().binding(home) == ("qwen3", "")

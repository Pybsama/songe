from types import SimpleNamespace

import pytest

from songe.cloud import CloudSettings, catalog, command, ledger


def test_choose_model_does_not_carry_previous_providers_model():
    args = SimpleNamespace(model="")
    openrouter_settings = CloudSettings(
        provider="openrouter", model="anthropic/claude-sonnet-5.5"
    )
    with pytest.raises(ValueError, match="--model"):
        command.choose_model(args, openrouter_settings, "custom", interactive=False)

    custom_settings = CloudSettings(provider="custom", model="my-custom-model")
    assert (
        command.choose_model(args, custom_settings, "openrouter", interactive=False)
        == catalog.RECOMMENDED
    )


def test_choose_budget_reprompts_nonfinite_and_out_of_range_values(monkeypatch):
    args = SimpleNamespace(budget=None)
    current = CloudSettings(budget_usd=2.0)
    answers = iter(["nan", "inf", "-5", "0", "9999", "2.5"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert command.choose_budget(args, current, interactive=True) == 2.5


def test_choose_budget_calls_reprompts_zero_oversized_and_unicode_digits(monkeypatch):
    args = SimpleNamespace(budget_calls=None)
    current = CloudSettings(provider="codex", budget_calls=20)
    answers = iter(["0", "99999", "²", "25"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert command.choose_budget_calls(args, current, "codex", interactive=True) == 25


def test_choose_provider_and_model_do_not_crash_on_unicode_digits(monkeypatch):
    monkeypatch.setattr(command.agents, "detect", lambda provider: {"found": False})
    current = CloudSettings(provider="openrouter", model="anthropic/claude-sonnet-5.5")

    provider_answers = iter(["²", "1"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(provider_answers))
    assert (
        command.choose_provider(SimpleNamespace(provider=""), current, interactive=True)
        == "openrouter"
    )

    model_answers = iter(["²"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(model_answers))
    assert (
        command.choose_model(
            SimpleNamespace(model=""), current, "openrouter", interactive=True
        )
        == "²"
    )


def test_catalog_base_url_and_provider_label_strip_whitespace():
    assert (
        catalog.base_url("custom", "  https://api.example.com/v1/  ")
        == "https://api.example.com/v1"
    )
    assert (
        catalog.provider_label("custom", "  https://api.example.com/v1  ")
        == "api.example.com"
    )


def test_ledger_calls_honors_until_without_since(store):
    for ts, purpose in ((100.0, "a"), (200.0, "b"), (300.0, "c")):
        ledger.record(
            store,
            at=ts,
            night="2026-12-04",
            purpose=purpose,
            provider="openrouter",
            model="m",
            sent=1,
            ok=1,
            sent_chars=10,
        )

    rows = ledger.calls(store, until=200.0)
    assert [row["purpose"] for row in rows] == ["a", "b"]

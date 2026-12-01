"""Tests for config loading: OLLAMA_URL env override (env > config.yaml > DEFAULTS)."""
import pytest
import yaml

from app import config as config_module


@pytest.fixture
def fresh_config(monkeypatch):
    """Reset the cached singleton so get_config() reloads, and restore it after."""
    monkeypatch.setattr(config_module, "_config", None)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    return config_module


def _yaml_ollama_url() -> str:
    data = yaml.safe_load((config_module.PROJECT_DIR / "config.yaml").read_text(encoding="utf-8")) or {}
    return ((data.get("ai") or {}).get("ollama") or {}).get(
        "url", config_module.DEFAULTS["ai"]["ollama"]["url"]
    )


class TestOllamaUrlOverride:
    def test_env_var_wins_over_config_yaml(self, fresh_config, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
        cfg = fresh_config.get_config()
        assert cfg.ai["ollama"]["url"] == "http://host.docker.internal:11434"

    def test_unset_uses_config_yaml_value(self, fresh_config):
        cfg = fresh_config.get_config()
        assert cfg.ai["ollama"]["url"] == _yaml_ollama_url()

    def test_shipped_config_works_outside_docker(self, fresh_config):
        # The non-Docker run must reach a local Ollama without extra setup.
        assert fresh_config.get_config().ai["ollama"]["url"] == "http://localhost:11434"

    def test_empty_env_var_is_ignored(self, fresh_config, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "   ")
        cfg = fresh_config.get_config()
        assert cfg.ai["ollama"]["url"] == _yaml_ollama_url()

    def test_other_ollama_keys_preserved(self, fresh_config, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
        cfg = fresh_config.get_config()
        assert cfg.ai["ollama"]["default_model"]
        assert cfg.ai["default_provider"]


class TestApplyEnvOverrides:
    def test_env_wins_over_defaults_when_yaml_empty(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "http://example:1234")
        cfg = config_module.Config.from_dict(config_module._apply_env_overrides({}))
        assert cfg.ai["ollama"]["url"] == "http://example:1234"

    def test_unset_falls_back_to_defaults(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_URL", raising=False)
        cfg = config_module.Config.from_dict(config_module._apply_env_overrides({}))
        assert cfg.ai["ollama"]["url"] == config_module.DEFAULTS["ai"]["ollama"]["url"]

    def test_does_not_mutate_input(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "http://example:1234")
        data = {"ai": {"ollama": {"url": "http://yaml:11434"}}}
        out = config_module._apply_env_overrides(data)
        assert data["ai"]["ollama"]["url"] == "http://yaml:11434"
        assert out["ai"]["ollama"]["url"] == "http://example:1234"

    def test_handles_null_sections(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_URL", "http://example:1234")
        out = config_module._apply_env_overrides({"ai": None})
        assert out["ai"]["ollama"]["url"] == "http://example:1234"

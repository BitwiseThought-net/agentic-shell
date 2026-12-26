import pytest
import builtins

from agentic_shell import settings


class TestLoadEnvConfig:
    def test_defaults_used_when_file_missing(self, isolated_cwd):
        settings.load_env_config(".env")
        assert settings.ENV_CONFIG == {
            "OLLAMA_HOST": "localhost",
            "OLLAMA_PORT": "11434",
            "OLLAMA_MODEL": "llama3",
        }

    def test_prints_notice_when_file_missing(self, isolated_cwd, capsys):
        settings.load_env_config(".env")
        out = capsys.readouterr().out
        assert ".env" in out
        assert "not found" in out

    def test_overrides_defaults_from_file(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("OLLAMA_HOST=example.internal\nOLLAMA_PORT=9999\n")
        settings.load_env_config(str(env_file))
        assert settings.ENV_CONFIG["OLLAMA_HOST"] == "example.internal"
        assert settings.ENV_CONFIG["OLLAMA_PORT"] == "9999"
        # Untouched default survives.
        assert settings.ENV_CONFIG["OLLAMA_MODEL"] == "llama3"

    def test_adds_arbitrary_new_keys(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("CUSTOM_KEY=custom_value\n")
        settings.load_env_config(str(env_file))
        assert settings.ENV_CONFIG["CUSTOM_KEY"] == "custom_value"

    def test_skips_blank_lines_and_comments(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("\n# a comment\nOLLAMA_MODEL=mixtral\n\n# trailing comment\n")
        settings.load_env_config(str(env_file))
        assert settings.ENV_CONFIG["OLLAMA_MODEL"] == "mixtral"

    def test_strips_surrounding_quotes_from_values(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text('OLLAMA_MODEL="mixtral"\nOLLAMA_HOST=\'my-host\'\n')
        settings.load_env_config(str(env_file))
        assert settings.ENV_CONFIG["OLLAMA_MODEL"] == "mixtral"
        assert settings.ENV_CONFIG["OLLAMA_HOST"] == "my-host"

    def test_line_without_equals_sign_is_ignored(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("THIS_LINE_HAS_NO_EQUALS\nOLLAMA_MODEL=phi3\n")
        settings.load_env_config(str(env_file))
        assert "THIS_LINE_HAS_NO_EQUALS" not in settings.ENV_CONFIG
        assert settings.ENV_CONFIG["OLLAMA_MODEL"] == "phi3"

    def test_value_containing_extra_equals_signs_is_preserved(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("SOME_URL=http://host:11434/api?x=1\n")
        settings.load_env_config(str(env_file))
        assert settings.ENV_CONFIG["SOME_URL"] == "http://host:11434/api?x=1"

    def test_clears_previous_config_before_reloading(self, isolated_cwd):
        env_file = isolated_cwd / ".env"
        env_file.write_text("STALE_KEY=stale_value\n")
        settings.load_env_config(str(env_file))
        assert "STALE_KEY" in settings.ENV_CONFIG

        env_file.write_text("OLLAMA_MODEL=llama3\n")
        settings.load_env_config(str(env_file))
        assert "STALE_KEY" not in settings.ENV_CONFIG

    def test_read_error_is_caught_and_reported(self, isolated_cwd, monkeypatch, capsys):
        env_file = isolated_cwd / ".env"
        env_file.write_text("OLLAMA_MODEL=llama3\n")

        real_open = builtins.open

        def boom(path, *args, **kwargs):
            if str(path) == str(env_file):
                raise IOError("disk exploded")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", boom)
        settings.load_env_config(str(env_file))
        out = capsys.readouterr().out
        assert "Error reading environmental configuration file" in out
        # Defaults were still populated before the failed read.
        assert settings.ENV_CONFIG["OLLAMA_MODEL"] == "llama3"


class TestEnvReadingProblems:
    def test_an_unreadable_env_is_reported_and_defaults_are_kept(self, tmp_path, capsys):
        folder = tmp_path / ".env"          # a directory where the file should be: open() fails
        folder.mkdir()
        settings.load_env_config(str(folder))
        assert "Error reading environmental configuration file" in capsys.readouterr().out
        assert settings.ENV_CONFIG["OLLAMA_HOST"] == "localhost"

    def test_reload_updates_the_same_dict_object_in_place(self, tmp_path):
        held = settings.ENV_CONFIG          # what other modules hold on to
        (tmp_path / ".env").write_text("OLLAMA_MODEL=other\n")
        settings.load_env_config(str(tmp_path / ".env"))
        assert settings.ENV_CONFIG is held and held["OLLAMA_MODEL"] == "other"

    @pytest.mark.parametrize("key", ["MY_API_KEY", "SOME_TOKEN", "DB_PASSWORD", "AWS_SECRET_ACCESS_KEY", "CLIENT_SECRET"])
    def test_any_secret_looking_value_triggers_the_permission_warning(self, tmp_path, capsys, key):
        import os
        if os.name != "posix":
            pytest.skip("POSIX permission bits")
        path = tmp_path / ".env"
        path.write_text(f"{key}=abc\n")
        os.chmod(path, 0o644)
        settings.load_env_config(str(path))
        assert "chmod 600" in capsys.readouterr().out

    def test_an_empty_secret_does_not_trigger_the_warning(self, tmp_path, capsys):
        import os
        if os.name != "posix":
            pytest.skip("POSIX permission bits")
        path = tmp_path / ".env"
        path.write_text("MY_API_KEY=\nOLLAMA_MODEL=x\n")
        os.chmod(path, 0o644)
        settings.load_env_config(str(path))
        assert "chmod" not in capsys.readouterr().out

    def test_setting_precedence_and_blank_handling(self, monkeypatch):
        settings.ENV_CONFIG["K"] = "from-file"
        assert settings.setting("K") == "from-file" and settings.setting("K", env=True) == "from-file"
        monkeypatch.setenv("K", "from-env")
        assert settings.setting("K") == "from-file" and settings.setting("K", env=True) == "from-env"
        monkeypatch.setenv("K", "   ")
        assert settings.setting("K", env=True) == "from-file"
        settings.ENV_CONFIG["N"] = None
        assert settings.setting("N", "dflt") == "dflt" and settings.setting("MISSING", "d") == "d"

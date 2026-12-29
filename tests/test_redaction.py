"""Redaction of secrets from text that is about to be sent to an LLM."""
import pytest

from agentic_shell import redaction
from agentic_shell.redaction import PLACEHOLDER, redact, secret_values, shorten
from agentic_shell.settings import ENV_CONFIG


class TestKnownValues:
    def test_secret_named_environment_variables_are_removed_wherever_they_appear(self, monkeypatch):
        monkeypatch.setenv("MY_SERVICE_TOKEN", "tok-1234567890abcdef")
        assert redact("a tok-1234567890abcdef b tok-1234567890abcdef") == f"a {PLACEHOLDER} b {PLACEHOLDER}"

    def test_dotenv_settings_count_too(self):
        ENV_CONFIG["DATABASE_PASSWORD"] = "correct-horse-battery"
        assert redact("pw is correct-horse-battery!") == f"pw is {PLACEHOLDER}!"

    @pytest.mark.parametrize("name", ["API_KEY", "OPENAI_API_KEY", "apikey", "GH_TOKEN", "CLIENT_SECRET", "DB_PASSWORD", "DB_PASSWD",
                                      "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "SSH_PRIVATE_KEY", "SERVICE_CREDENTIALS"])
    def test_names_that_look_secret(self, monkeypatch, name):
        monkeypatch.setenv(name, "value-12345678")
        assert "value-12345678" in secret_values()

    @pytest.mark.parametrize("name", ["PATH", "HOME", "OLLAMA_MODEL", "LANG", "EDITOR", "KEYBOARD_LAYOUT_X"])
    def test_ordinary_names_are_not_treated_as_secrets(self, monkeypatch, name):
        monkeypatch.setenv(name, "ordinary-value-123")
        assert "ordinary-value-123" not in secret_values()

    def test_short_values_are_ignored_so_ordinary_words_are_not_blanked_out(self, monkeypatch):
        monkeypatch.setenv("SOME_TOKEN", "abc")
        assert redact("abc abc abc") == "abc abc abc"

    def test_extra_secrets_are_removed_too_even_with_innocent_names(self):
        assert redact("seen plainSecretValue99 here", extra=["plainSecretValue99"]) == f"seen {PLACEHOLDER} here"

    def test_non_string_and_blank_inputs_are_tolerated(self, monkeypatch):
        assert redact("text", extra=[None, 5, "", "   ", "short"]) == "text"
        assert redact(12345) == "12345"
        monkeypatch.setitem(ENV_CONFIG, "X_TOKEN", None)
        assert isinstance(secret_values(), list)

    def test_the_longest_secret_wins_when_one_contains_another(self, monkeypatch):
        monkeypatch.setenv("A_SECRET", "supersecret-1")
        monkeypatch.setenv("B_SECRET", "supersecret-1-extended")
        assert redact("x supersecret-1-extended y") == f"x {PLACEHOLDER} y"


class TestShapes:
    @pytest.mark.parametrize("text", [
        "sk-abcdefghijklmnopqrstuvwxyz0123", "AKIAABCDEFGHIJKLMNOP", "ghp_" + "a" * 36, "gho_" + "B1" * 20,
        "xoxb-1234567890-abcdefghij", "AIza" + "x" * 35,
    ])
    def test_well_known_token_formats(self, text):
        assert redact(f"value: {text} end") == f"value: {PLACEHOLDER} end"

    def test_bearer_tokens_keep_the_word(self):
        assert redact("Authorization: Bearer abcdefghijklmnopqrstuvwxyz.123") == f"Authorization: Bearer {PLACEHOLDER}"

    def test_credentials_inside_urls(self):
        assert redact("clone https://user:p4ss@git.test/repo.git") == f"clone https://{PLACEHOLDER}@git.test/repo.git" # trufflehog:ignore
        assert redact("https://git.test/repo.git") == "https://git.test/repo.git"      # no credentials: untouched

    def test_private_key_blocks_across_lines(self):
        text = "before\n-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\nBBBB\n-----END OPENSSH PRIVATE KEY-----\nafter"
        assert redact(text) == f"before\n{PLACEHOLDER}\nafter"

    @pytest.mark.parametrize("line,expected", [
        ("DB_PASSWORD=hunter2hunter2", f"DB_PASSWORD={PLACEHOLDER}"),
        ("export API_KEY=abcdef", f"export API_KEY={PLACEHOLDER}"),
        ("  github_token: abc123xyz", f"  github_token: {PLACEHOLDER}"),
        ("client-secret = 'a b c'", f"client-secret = '{PLACEHOLDER}'"),
        ("password: hunter2", f"password: {PLACEHOLDER}"),
    ])
    def test_name_value_lines_in_config_files(self, line, expected):
        assert redact(line) == expected

    def test_ordinary_text_is_untouched(self):
        text = "region=eu\nWARNING: disk at 91%\nhttps://example.test/path?x=1\ntokenizer loaded; keyboard ready"
        assert redact(text) == text


class TestShorten:
    def test_short_text_is_returned_whole(self):
        assert shorten("abc", 10) == "abc" and shorten("a" * 10, 10) == "a" * 10

    def test_long_text_keeps_its_start_and_its_end(self):
        out = shorten("HEAD" + "m" * 1000 + "TAIL", 100)
        assert out.startswith("HEAD") and out.endswith("TAIL") and "[... 908 characters omitted ...]" in out

    def test_the_result_stays_close_to_the_limit(self):
        assert len(shorten("x" * 10000, 500)) < 500 + 60

    def test_nothing_is_lost_from_a_text_that_just_fits(self):
        text = "line\n" * 20
        assert shorten(text, len(text)) == text


class TestStructuredFiles:
    """Secrets in JSON / YAML / TOML / shell files, the shapes real config files actually have."""

    def test_pretty_printed_json(self):
        text = '{\n  "name": "demo",\n  "api_token": "tok_live_9f8e7d6c5b4a3210",\n  "region": "eu"\n}'
        out = redact(text)
        assert "tok_live" not in out and '"api_token": "[REDACTED]"' in out and '"name": "demo"' in out and '"region": "eu"' in out

    def test_inline_json_and_several_keys_on_one_line(self):
        out = redact('{"user": "bob", "password": "pa ss word", "token":"abc123xyz", "ok": true}')
        assert out == '{"user": "bob", "password": "[REDACTED]", "token":"[REDACTED]", "ok": true}'

    def test_a_number_valued_secret(self):
        assert redact('  "db_password": 12345678,') == f'  "db_password": {PLACEHOLDER}'

    @pytest.mark.parametrize("line", ["api_key: 'abc def'", 'API_KEY="abc def"', "secret_key = \"xyz\"", "[auth]\ntoken = 'abc'"])
    def test_yaml_toml_and_shell_quoted_values(self, line):
        out = redact(line)
        assert PLACEHOLDER in out and "abc" not in out.replace("[REDACTED]", "") and "xyz" not in out

    def test_stripe_style_keys(self):
        assert redact("key sk_live_abcdefghijklmnop1234 and rk_test_abcdefghijklmnop1234") == f"key {PLACEHOLDER} and {PLACEHOLDER}"

    @pytest.mark.parametrize("text", [
        '"tokenizer": "bert-base"', "max_tokens: 4096", "password_policy: strict", '"secretary": "Ann"', "tokens=12",
        "keyboard: us", '"description": "reset your password here"', "credential_helper = store-x",
    ])
    def test_keys_that_merely_contain_a_secret_word_are_left_alone(self, text):
        assert redact(text) == text

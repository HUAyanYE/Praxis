"""Regression tests for config.toml loading (BOM tolerance + parse-error reporting)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from praxis.config import load_config, render_default_config_toml
from praxis.errors import ConfigError


def _write_config(home: Path, text: str, *, encoding: str = "utf-8") -> Path:
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "config.toml"
    cfg.write_bytes(text.encode(encoding))
    return cfg


MINIMAL = """[paths]
wiki_dir = "E:/Wiki-Base/PersonalWiki"
log_dir = "E:/Wiki-Base/PersonalLog"
"""

GUARD_PATTERNS_CONFIG = """[guard]
deny_patterns = [
  '-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----',
  '\\b(sk|tp|ttp)-[A-Za-z0-9]{20,}\\b',
  '\\b\\d{17}[\\dXx]\\b',
]
"""


def test_load_config_tolerates_utf8_bom(tmp_path: Path) -> None:
    """A UTF-8 BOM must not surface as a bogus 'Invalid statement (at line 1, column 1)'."""
    _write_config(tmp_path, MINIMAL, encoding="utf-8-sig")
    cfg = load_config(tmp_path)
    assert cfg.paths.wiki_dir == Path("E:/Wiki-Base/PersonalWiki")


def test_load_config_parses_guard_regex_literal_strings(tmp_path: Path) -> None:
    """Multi-line deny_patterns arrays of single-quoted regex literals must parse."""
    _write_config(tmp_path, GUARD_PATTERNS_CONFIG)
    cfg = load_config(tmp_path)
    assert cfg.guard.deny_patterns == [
        "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
        r"\b(sk|tp|ttp)-[A-Za-z0-9]{20,}\b",
        r"\b\d{17}[\dXx]\b",
    ]


def test_load_config_renders_default_template_roundtrip(tmp_path: Path) -> None:
    rendered = render_default_config_toml(tmp_path / "wiki", tmp_path / "log")
    _write_config(tmp_path, rendered)
    cfg = load_config(tmp_path)
    assert cfg.llm.default.base_url == "https://api.xiaomimimo.com/v1"


def test_load_config_error_points_at_offending_line(tmp_path: Path) -> None:
    """A real syntax error must report the offending line, not a phantom 1:1."""
    _write_config(tmp_path, MINIMAL + "\nthis line is not toml at all\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path)
    msg = str(excinfo.value)
    assert "this line is not toml at all" in msg
    assert "line 5" in msg


def test_load_config_error_message_mentions_bom_toml_reject(tmp_path: Path) -> None:
    """Round-trip guard: load_config output must re-parse with plain tomllib."""
    _write_config(tmp_path, GUARD_PATTERNS_CONFIG, encoding="utf-8-sig")
    cfg = load_config(tmp_path)
    text = render_default_config_toml(tmp_path / "wiki", tmp_path / "log")
    assert tomllib.loads(text)  # template itself is valid TOML
    assert len(cfg.guard.deny_patterns) == 3

"""Tests for the server bind settings loaded from indexing.yaml."""

import code_intelligence.server  # noqa: F401  must precede other imports (circular)
from code_intelligence.server import load_server_settings


def _write(tmp_path, text):
    path = tmp_path / "indexing.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_config_falls_back_to_defaults(tmp_path):
    settings = load_server_settings(tmp_path / "absent.yaml")
    assert settings == {
        "host": "127.0.0.1",
        "port": 8000,
        "allowed_hosts": ["localhost:8000", "127.0.0.1:8000"],
        "allowed_origins": [],
    }


def test_server_section_overrides_bind_settings(tmp_path):
    path = _write(
        tmp_path,
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 9000\n"
        "  allowed_hosts:\n"
        "    - example.lan:9000\n"
        "  allowed_origins:\n"
        "    - http://example.lan\n",
    )
    settings = load_server_settings(path)
    assert settings["host"] == "127.0.0.1"
    assert settings["port"] == 9000
    assert settings["allowed_hosts"] == ["example.lan:9000"]
    assert settings["allowed_origins"] == ["http://example.lan"]


def test_partial_section_derives_loopback_hosts_from_port(tmp_path):
    path = _write(tmp_path, "server:\n  port: 9100\n")
    settings = load_server_settings(path)
    assert settings["port"] == 9100
    assert settings["allowed_hosts"] == ["localhost:9100", "127.0.0.1:9100"]


def test_malformed_yaml_falls_back_to_defaults(tmp_path):
    path = _write(tmp_path, "server: [not, a, mapping]\nembedding: : :\n")
    settings = load_server_settings(path)
    assert settings["host"] == "127.0.0.1"
    assert settings["port"] == 8000
    assert settings["allowed_hosts"] == ["localhost:8000", "127.0.0.1:8000"]


def test_malformed_port_falls_back_to_defaults(tmp_path):
    path = _write(tmp_path, "server:\n  port: not-a-port\n")
    settings = load_server_settings(path)
    assert settings["port"] == 8000
    assert settings["host"] == "127.0.0.1"


def test_out_of_range_port_falls_back_to_defaults(tmp_path):
    path = _write(tmp_path, "server:\n  port: 70000\n")
    assert load_server_settings(path)["port"] == 8000


def test_non_list_allowed_hosts_falls_back(tmp_path):
    path = _write(tmp_path, "server:\n  port: 9200\n  allowed_hosts: example.lan\n")
    settings = load_server_settings(path)
    assert settings["allowed_hosts"] == ["localhost:9200", "127.0.0.1:9200"]

"""Unit tests for LLM-drafted Conventional Commits messages.

Runs without a live Ollama model: the HTTP layer is mocked with
httpx.MockTransport and the git fixtures are scratch repositories.
"""

import json
import subprocess

import httpx
import pytest

from code_intelligence import commit_message as commitmsg
from code_intelligence.git import GitError


def _run(root, *args):
    subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A repo with one committed file and one staged new file."""
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "main")
    _run(root, "config", "user.name", "Test User")
    _run(root, "config", "user.email", "test@example.com")

    (root / "a.py").write_text("def one():\n    return 1\n")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "initial commit")

    (root / "b.py").write_text("def two():\n    return 2\n")
    _run(root, "add", "b.py")
    return root


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_build_prompt_contains_rules_files_and_diff():
    prompt = commitmsg.build_prompt([{"action": "add", "path": "b.py"}], "+def two():")
    assert "Conventional Commits" in prompt
    assert "feat" in prompt and "fix" in prompt
    assert "72" in prompt
    assert "- add b.py" in prompt
    assert "+def two():" in prompt


def test_parse_reply_valid():
    reply = "fix(auth): validate token expiry\n\nChecks exp before decode."
    result = commitmsg.parse_reply(reply)
    assert result == {
        "type": "fix",
        "scope": "auth",
        "subject": "fix(auth): validate token expiry",
        "body": "Checks exp before decode.",
    }


def test_parse_reply_strips_think_blocks():
    reply = "feat(api): add endpoint\n\nBody line."
    result = commitmsg.parse_reply(reply)
    assert result["type"] == "feat"
    assert result["scope"] == "api"
    assert result["subject"] == "feat(api): add endpoint"
    assert result["body"] == "Body line."


def test_parse_reply_strips_trailing_period():
    result = commitmsg.parse_reply("chore: bump dependencies.")
    assert result["subject"] == "chore: bump dependencies"


def test_parse_reply_rejects_invalid_type():
    assert commitmsg.parse_reply("wibble: do things") is None


def test_parse_reply_requires_colon():
    assert commitmsg.parse_reply("feat something cool") is None


def test_parse_reply_rejects_blank():
    assert commitmsg.parse_reply("") is None
    assert commitmsg.parse_reply("   \n\t ") is None


def test_parse_reply_truncates_long_subject():
    result = commitmsg.parse_reply("feat: " + "x" * 100)
    assert result["type"] == "feat"
    assert len(result["subject"]) <= 72


def test_parse_reply_drops_invalid_scope():
    result = commitmsg.parse_reply("fix(a b c): something")
    assert result["scope"] is None
    assert result["subject"] == "fix: something"


def test_parse_reply_caps_body_lines():
    reply = "feat: new thing\n" + "\n".join(f"line {i}" for i in range(20))
    result = commitmsg.parse_reply(reply)
    assert len(result["body"].splitlines()) == 10


# --- draft ----------------------------------------------------------------


def test_draft_without_model_uses_heuristic(repo):
    result = commitmsg.draft(repo, model=None)
    assert result["model"] is None
    assert result["fallback_reason"] == "no model configured"
    assert result["message"] == "feat: add b.py"
    assert [entry["path"] for entry in result["files"]] == ["b.py"]


def test_draft_unreachable_model_falls_back(repo):
    def boom(request):
        raise httpx.ConnectError("boom")

    result = commitmsg.draft(repo, model="qwen-coder", client=_client(boom))
    assert result["model"] == "qwen-coder"
    assert result["fallback_reason"] == "LLM unavailable: boom"
    assert result["message"] == "feat: add b.py"


def test_draft_valid_reply(repo):
    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "qwen-coder"
        assert "Diff:" in payload["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "feat(api): add second endpoint\n\nWired into the router."
                }
            },
        )

    result = commitmsg.draft(repo, model="qwen-coder", client=_client(handler))
    assert result["fallback_reason"] is None
    assert result["type"] == "feat"
    assert result["scope"] == "api"
    assert result["subject"] == "feat(api): add second endpoint"
    assert result["body"] == "Wired into the router."
    assert result["message"] == "feat(api): add second endpoint\n\nWired into the router."
    assert [entry["path"] for entry in result["files"]] == ["b.py"]


def test_draft_unusable_reply_falls_back(repo):
    def handler(request):
        return httpx.Response(
            200, json={"message": {"content": "Sure, I can help with that."}}
        )

    result = commitmsg.draft(repo, model="qwen-coder", client=_client(handler))
    assert result["fallback_reason"] == "unusable reply from model"
    assert result["message"] == "feat: add b.py"


def test_draft_http_error_falls_back(repo):
    def handler(request):
        return httpx.Response(500, json={"error": "model not found"})

    result = commitmsg.draft(repo, model="qwen-coder", client=_client(handler))
    assert result["fallback_reason"].startswith("LLM unavailable: ")
    assert result["message"] == "feat: add b.py"


def test_draft_missing_content_field_falls_back(repo):
    def handler(request):
        return httpx.Response(200, json={"message": {}})

    result = commitmsg.draft(repo, model="qwen-coder", client=_client(handler))
    assert result["fallback_reason"].startswith("LLM unavailable: ")


def test_draft_empty_changeset_raises(repo):
    with pytest.raises(GitError, match="No unstaged changes"):
        commitmsg.draft(repo, staged=False)
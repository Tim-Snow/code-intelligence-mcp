"""LLM-drafted Conventional Commits messages, with a deterministic fallback.

Sends a bounded diff of the staged worktree (or a base revision) to the
local Ollama chat model configured under ``commit_message:`` in
``indexing.yaml`` and asks it to write a Conventional Commits message.
The reply is strictly validated (allowed types, 72-character subject,
bounded body); when no model is configured, the model is unreachable,
or the reply fails validation, the deterministic heuristic from
``git_changeset.commit_message`` is returned instead. ``git.py`` itself
stays read-only and model-free.
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx

from code_intelligence import git as gitops
from code_intelligence.constants import DEFAULT_OLLAMA_BASE_URL
from code_intelligence.git_changeset import commit_message

DEFAULT_BASE_URL = DEFAULT_OLLAMA_BASE_URL
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_DIFF_CHARS = 8000

MAX_SUBJECT_CHARS = 72
MAX_BODY_LINES = 10

ALLOWED_TYPES = (
    "build",
    "ci",
    "chore",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)

_THINK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_SUBJECT = re.compile(r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()]+)\))?: (?P<text>.+)$")
_SCOPE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")


def build_prompt(files: list[dict], diff: str) -> str:
    """Build the user prompt for the chat model."""
    file_lines = "\n".join(f"- {entry['action']} {entry['path']}" for entry in files)
    return f"""Write a Conventional Commits message for the changes below.

Rules:
- First line: type(scope): description, with an optional scope.
- type must be exactly one of: {", ".join(ALLOWED_TYPES)}.
- Judge the change from the diff itself, not only the file names.
- description in imperative mood, starting lowercase; the first line must be at most {MAX_SUBJECT_CHARS} characters; no trailing period.
- Reply with the message only: no quotes, no markdown, no explanation.
- Add a short body (at most {MAX_BODY_LINES} lines) only if the change needs explaining.

Changed files:
{file_lines}

Diff:
{diff}
"""


def parse_reply(reply: str) -> dict | None:
    """Validate a model reply into a message dict, or None if unusable.

    Returns ``{"type", "scope", "subject", "body"}`` where ``subject`` is
    the full first line (``type(scope): description``). Qwen-style
    ``think`` blocks are stripped first.
    """
    text = _THINK.sub("", reply or "").strip()
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None
    match = _SUBJECT.match(lines[0])
    if not match:
        return None
    ctype = match["type"].lower()
    if ctype not in ALLOWED_TYPES:
        return None
    description = match["text"].strip()
    if not description:
        return None
    scope = (match["scope"] or "").strip()
    if scope and not _SCOPE.match(scope):
        scope = ""
    if description.endswith("."):
        description = description[:-1].rstrip()
    prefix = f"{ctype}({scope})" if scope else ctype
    if len(f"{prefix}: {description}") > MAX_SUBJECT_CHARS:
        room = MAX_SUBJECT_CHARS - len(f"{prefix}: ")
        description = description[:room].rstrip()
        if not description:
            return None
    subject = f"{prefix}: {description}"
    body_lines = lines[1 : 1 + MAX_BODY_LINES]
    return {
        "type": ctype,
        "scope": scope or None,
        "subject": subject,
        "body": "\n".join(body_lines),
    }


def draft(
    root: Path,
    *,
    staged: bool = True,
    base: str | None = None,
    model: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT,
    git_timeout: int = gitops.DEFAULT_TIMEOUT,
    max_diff_chars: int = DEFAULT_MAX_DIFF_CHARS,
    client: httpx.Client | None = None,
) -> dict:
    """Draft a Conventional Commits message from a changeset.

    Summarizes the index (staged changes) by default, the worktree when
    ``staged`` is False, or the diff against ``base`` when that is given.
    Asks the local Ollama chat model to write the message from the
    bounded diff, validating the reply. When ``model`` is None, the model
    is unreachable, or the reply fails validation, falls back to the
    deterministic ``commit_message`` heuristic (``git_changeset``). The result
    carries ``model`` (None for the heuristic) and ``fallback_reason`` (None on
    success), plus the heuristic's ``files`` and ``truncated`` fields.
    Raises ``gitops.GitError`` for an empty changeset or invalid base.
    """
    heuristic = commit_message(
        root,
        staged=staged,
        base=base,
        timeout=git_timeout,
    )
    if model is None:
        return {**heuristic, "model": None, "fallback_reason": "no model configured"}

    try:
        diff_info = gitops.diff(
            root,
            staged=staged,
            base=base,
            timeout=git_timeout,
        )
        diff_text = diff_info["diff"][:max_diff_chars]
        reply = ask(
            base_url,
            model,
            build_prompt(heuristic["files"], diff_text),
            timeout=timeout,
            client=client,
        )
    except (gitops.GitError, httpx.HTTPError, KeyError, ValueError, RuntimeError) as exc:
        return {
            **heuristic,
            "model": model,
            "fallback_reason": f"LLM unavailable: {exc}",
        }

    parsed = parse_reply(reply)
    if parsed is None:
        return {**heuristic, "model": model, "fallback_reason": "unusable reply from model"}

    message = parsed["subject"]
    if parsed["body"]:
        message = f"{parsed['subject']}\n\n{parsed['body']}"
    return {
        **heuristic,
        **parsed,
        "message": message,
        "model": model,
        "fallback_reason": None,
    }


def ask(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
) -> str:
    """Ask the Ollama chat model and return the raw reply text.

    ``client`` is injectable for tests; a new client is opened and closed
    when omitted. Raises on connection failures or non-2xx responses.
    """
    own_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        response = http.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2},
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    finally:
        if own_client:
            http.close()

"""Draft and maintain evaluation questions for each configured project.

Samples symbols from the project's lexical index and asks a local Ollama chat
model for a question that each one answers. The sampled symbol is the expected
answer. Output goes to ``evaluation/local/``, which is not tracked by Git.

An existing set is kept, except that generated questions whose code changed or
disappeared are replaced. Questions without ``generated_by`` are never touched.
"""

import argparse
import json
import random
import re
from pathlib import Path

import httpx
import yaml

from code_intelligence.constants import resolve_index_path
from code_intelligence.discovery import ALL_LANGUAGES
from code_intelligence.evaluate_retrieval import (
    BASE_DIR,
    LOCAL_DIR,
    load_cases,
    stale_reason,
    symbol_hashes,
)
from code_intelligence.storage.lexical import LexicalStore, normalize_identifiers

# Declarations substantial enough to be the answer to a question.
KINDS = (
    "function",
    "method",
    "class",
    "struct",
    "interface",
    "trait",
    "enum",
    "record",
    "object",
    "type",
)
MIN_LINES = 5
MAX_SOURCE_CHARS = 4000
TEST_PATH = re.compile(r"(^|/)(tests?|__tests__)/|(^|/)test_|[._](test|spec)\.|Tests?\.(java|kt)$")

PROMPT = """Write one search query for a code search tool, as a question.
The person asking cannot see any code and does not know where it is. They want
to find the {kind} shown below among many similar ones in the project.

- Say specifically what it does: the problem, inputs, rules or result.
- The topic words hint at the feature or subject. Mention what helps tell this
  code apart, including the programming language, in plain words.
- Never write "this function", "this code" or anything else that points at it.
- Do not use names of functions, classes, variables or files.
- Reply with the question only, at most 35 words.

Bad: What does this function do?
Good: How is the late fee for an overdue invoice increased each week?

Topic words: {topic}
Language: {language}

{source}"""

# "What does this function do?" identifies nothing to someone searching.
POINTS_AT_CODE = re.compile(
    r"\b(this|these|the (above|given|following|provided))\s+(\w+\s+)?"
    r"(function|method|code|program|struct|enum|class|type|snippet|script|"
    r"module|interface|trait|record|object)\b",
    re.IGNORECASE,
)


# Paths are indexed, so naming one hands keyword search the answer.
NAMES_A_FILE = re.compile(
    r"\w/\w+/|\b[\w-]+\.(" + "|".join(s.lstrip(".") for s in ALL_LANGUAGES) + r")\b"
)


def topic_words(file_path: str) -> str:
    """A path as plain words, so the model has nothing to copy verbatim."""
    parts = Path(file_path).with_suffix("").parts
    return normalize_identifiers(
        " ".join(part for part in parts if part not in ("src", "main", "lib"))
    ).strip()


def sample_symbols(store: LexicalStore, project: str, seed: int = 0) -> list[dict]:
    """Candidate symbols, ordered to cover as many files as possible."""
    marks = ",".join("?" for _ in KINDS)
    rows = store.fetchall(
        f"""
        SELECT file_path, symbol_name, symbol_kind, source
        FROM code_chunks
        WHERE project = ? AND symbol_kind IN ({marks})
            AND end_line - start_line + 1 >= ?
            AND symbol_name NOT LIKE '<%'
        ORDER BY file_path, start_line
        """,
        (project, *KINDS, MIN_LINES),
    )
    by_file: dict[str, list[dict]] = {}
    for row in rows:
        if not TEST_PATH.search(row["file_path"]):
            by_file.setdefault(row["file_path"], []).append(dict(row))

    # A fixed seed makes regeneration pick the same symbols.
    shuffle = random.Random(seed).shuffle
    groups = list(by_file.values())
    shuffle(groups)
    for group in groups:
        shuffle(group)

    ordered = []
    while groups:
        ordered.extend(group.pop() for group in groups)
        groups = [group for group in groups if group]
    return ordered


def clean_question(reply: str, symbol_name: str) -> str | None:
    """The question in a model reply, or None if it is unusable."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    if not reply:
        return None
    question = reply.splitlines()[0].strip().strip('"')
    if not question.endswith("?") or not 15 <= len(question) <= 250:
        return None
    if POINTS_AT_CODE.search(question) or NAMES_A_FILE.search(question):
        return None
    if f"`{symbol_name}`" in question:
        return None

    # A question that names the symbol only tests exact-word matching. A
    # one-word lower-case name such as "search" is ordinary English, though.
    words = normalize_identifiers(symbol_name).split()
    # So is a short code-like name such as "pt1".
    distinctive = len(words) > 1 or not (symbol_name.isalpha() and symbol_name.islower())
    if distinctive and (
        symbol_name.lower() in question.lower()
        or f" {' '.join(words)} " in f" {normalize_identifiers(question)} "
    ):
        return None
    return question


def generate_cases(
    symbols: list[dict],
    ask,
    count: int,
    model: str,
    hashes: dict[tuple[str, str], str],
) -> list[dict]:
    cases = []
    seen = set()
    # Bounded, so a model that never complies cannot walk a whole repository.
    for symbol in symbols[: count * 3]:
        if len(cases) == count:
            break
        key = (symbol["file_path"], symbol["symbol_name"])
        if key in seen:
            continue
        prompt = PROMPT.format(
            kind=symbol["symbol_kind"],
            topic=topic_words(symbol["file_path"]) or "none",
            language=ALL_LANGUAGES.get(Path(symbol["file_path"]).suffix, "unknown"),
            source=symbol["source"][:MAX_SOURCE_CHARS],
        )
        question = clean_question(ask(prompt), symbol["symbol_name"])
        if question is None or question.lower() in seen:
            continue
        seen.update({key, question.lower()})
        cases.append(
            {
                "query": question,
                "expected": [{"file": key[0], "symbol": key[1]}],
                "generated_by": model,
                "source_hash": hashes[key],
            }
        )
    return cases


def update_question_set(
    path: Path,
    database: Path,
    project: str,
    ask,
    count: int,
    model: str,
    force: bool = False,
) -> str | None:
    """Create or refresh one question set; describe the change, if any.

    Nothing is written if the model fails, the index is empty or the file is
    edited while questions are being generated.
    """
    before = path.read_text(encoding="utf-8") if path.exists() else None
    existing = load_cases(path) if before is not None else []

    store = LexicalStore(database)
    try:
        hashes = symbol_hashes(store, project)
        symbols = sample_symbols(store, project)
    finally:
        store.close()

    # An empty index (e.g. an unmounted source tree) says nothing about
    # which questions are still valid.
    if not hashes:
        return None

    handwritten = [case for case in existing if "generated_by" not in case]
    generated = [case for case in existing if "generated_by" in case]
    kept = []
    if not force:
        kept = [case for case in generated if not stale_reason(case, hashes)]
    # Replace only what expired, so questions deleted by hand stay deleted.
    wanted = count if force or before is None else len(generated) - len(kept)

    covered = {
        (answer["file"], answer.get("symbol"))
        for case in handwritten + kept
        for answer in case["expected"]
    }
    added = (
        generate_cases(
            [s for s in symbols if (s["file_path"], s["symbol_name"]) not in covered],
            ask,
            wanted,
            model,
            hashes,
        )
        if wanted
        else []
    )

    removed = len(generated) - len(kept)
    if not added and not removed:
        return None
    cases = handwritten + kept + added
    if not cases:
        return None

    current = path.read_text(encoding="utf-8") if path.exists() else None
    if current != before:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    temporary.replace(path)
    return f"{len(cases)} questions ({len(added)} new, {removed} retired)"


def ollama_ask(client: httpx.Client, base_url: str, model: str):
    url = f"{base_url.rstrip('/')}/api/chat"

    def ask(prompt: str) -> str:
        response = client.post(
            url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2},
            },
        )
        if response.is_error:
            raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
        return response.json()["message"]["content"]

    return ask


def main():
    parser = argparse.ArgumentParser(
        description="Draft retrieval evaluation questions with a local model"
    )
    parser.add_argument("--model", required=True, help="Ollama chat model (see: ollama list)")
    parser.add_argument("--project", help="Default: every enabled project")
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--force", action="store_true", help="Regenerate all generated questions")
    args = parser.parse_args()

    projects = yaml.safe_load((BASE_DIR / "config" / "projects.yaml").read_text(encoding="utf-8"))[
        "projects"
    ]
    indexing = yaml.safe_load((BASE_DIR / "config" / "indexing.yaml").read_text(encoding="utf-8"))[
        "embedding"
    ]

    if args.project:
        if args.project not in projects:
            raise SystemExit(f"Unknown project: {args.project}")
        names = [args.project]
    else:
        names = [name for name, config in projects.items() if config.get("enabled", True)]

    failed = []

    with httpx.Client(timeout=300) as client:
        ask = ollama_ask(client, indexing["base_url"], args.model)

        for name in names:
            print(f"\n=== {name} ===")
            output = LOCAL_DIR / f"{name}.json"
            database = resolve_index_path(name, projects[name]) / "lexical.db"
            if not database.is_file():
                print(f"No index at {database}; index the project first")
                failed.append(name)
                continue

            try:
                change = update_question_set(
                    output,
                    database,
                    name,
                    ask,
                    args.count,
                    args.model,
                    args.force,
                )
            except (RuntimeError, httpx.HTTPError) as error:
                raise SystemExit(f"Generation failed: {error}")

            if change:
                print(f"{output}: {change}")
            elif output.exists():
                print(f"{output} is up to date")
            else:
                print("No usable questions")
                failed.append(name)

    if failed:
        raise SystemExit(f"\nNo questions for: {', '.join(failed)}")


if __name__ == "__main__":
    main()

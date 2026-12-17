"""Keep generated evaluation questions current while the server runs.

Enabled by a ``question_generation`` section in ``config/indexing.yaml``. A
missing set is generated once a project is indexed. An existing one is checked
after the index has been unchanged for ``quiet_minutes``.
"""

import logging
import threading
import time

import httpx

from code_intelligence.evaluate_retrieval import LOCAL_DIR
from code_intelligence.generate_questions import ollama_ask, update_question_set
from code_intelligence.storage.lexical import LexicalStore


logger = logging.getLogger("code-intelligence.questions")

POLL_SECONDS = 30
RETRY_SECONDS = 1800


class QuestionMaintainer:
    def __init__(self, state, settings: dict, base_url: str):
        self.state = state
        self.model = settings["model"]
        self.count = int(settings.get("count", 25))
        self.quiet_seconds = float(settings.get("quiet_minutes", 30)) * 60
        self.base_url = base_url
        self.stop_event = threading.Event()
        # Per project: index state, when first seen, and whether handled.
        self.seen: dict[str, tuple[int, float, bool]] = {}
        self.retry_after: dict[str, float] = {}
        # A daemon, so a slow model call never delays shutdown.
        self.thread = threading.Thread(
            target=self._run, name="question-maintainer", daemon=True
        )

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def _run(self):
        with httpx.Client(timeout=300) as client:
            model_ask = ollama_ask(client, self.base_url, self.model)

            def ask(prompt: str) -> str:
                if self.stop_event.is_set():
                    raise RuntimeError("Server is stopping")
                return model_ask(prompt)

            while not self.stop_event.is_set():
                self.step(ask, time.monotonic())
                self.stop_event.wait(POLL_SECONDS)

    def step(self, ask, now: float):
        with self.state.lock:
            projects = [(p.name, p.index_path) for p in self.state.projects.values()]

        for name, index_path in projects:
            if self.stop_event.is_set():
                return
            try:
                self._check(name, index_path, ask, now)
            except Exception as error:
                if not self.stop_event.is_set():
                    logger.warning(
                        "Could not update evaluation questions for %s: %s",
                        name, error,
                    )
                    self.retry_after[name] = now + RETRY_SECONDS

    def _check(self, name, index_path, ask, now: float):
        if now < self.retry_after.get(name, 0):
            return
        watcher = self.state.watcher
        if watcher is not None:
            status = watcher.status(name)
            if status["pending_events"] or status["in_flight_files"]:
                return

        database = index_path / "lexical.db"
        if not database.is_file():
            return
        # Own connection: the runtime may be unloaded while this runs.
        store = LexicalStore(database)
        try:
            states = store.file_states(name)
        finally:
            store.close()

        fingerprint = hash(tuple(sorted(states.items())))
        previous, since, handled = self.seen.get(name, (None, now, False))
        if fingerprint != previous:
            since, handled = now, False
        self.seen[name] = (fingerprint, since, handled)

        path = LOCAL_DIR / f"{name}.json"
        missing = not path.exists()
        if not missing and (handled or now - since < self.quiet_seconds):
            return

        change = update_question_set(
            path, database, name, ask, self.count, self.model
        )
        self.seen[name] = (fingerprint, since, True)
        if change:
            logger.info("Evaluation questions for %s: %s", name, change)
        elif not path.exists():
            # Nothing usable; do not ask the model again until much later.
            self.retry_after[name] = now + RETRY_SECONDS

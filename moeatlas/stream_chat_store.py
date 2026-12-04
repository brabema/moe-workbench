"""Durable local storage for streamed chat conversations and routing results."""

import json
import os
import sqlite3
import threading
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path


_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    limits TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id),
    prompt TEXT NOT NULL,
    reply TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'incomplete' CHECK (status IN ('incomplete', 'complete')),
    report TEXT
);
CREATE INDEX IF NOT EXISTS turns_by_chat ON turns(chat_id, id);
CREATE TABLE IF NOT EXISTS routes (
    turn_id INTEGER NOT NULL REFERENCES turns(id),
    layer INTEGER NOT NULL,
    experts TEXT NOT NULL,
    PRIMARY KEY (turn_id, layer)
);
COMMIT;
"""


def _default_path():
    override = os.environ.get("MOEATLAS_CHAT_DB")
    if override:
        return Path(override)
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not data_home.is_absolute():
        data_home = Path.home() / ".local" / "share"
    return data_home / "moeatlas" / "streamed-chats.sqlite3"


def _pack(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class ChatStore:
    """Keep local chat turns with an atomic commit for each published update."""

    def __init__(self, path=None):
        self.path = (Path(path) if path is not None else _default_path()).expanduser().resolve()
        self._schema_lock = threading.Lock()
        self._initialized = False

    def _ensure_file(self):
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return
        os.close(fd)

    @contextmanager
    def _connect(self):
        if not self._initialized:
            self._ensure_file()
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            if not self._initialized:
                with self._schema_lock:
                    if not self._initialized:
                        db.executescript(_SCHEMA)
                        self._initialized = True
            yield db

    def list_chats(self):
        with self._connect() as db:
            rows = db.execute("SELECT id, title, source, updated_at FROM chats ORDER BY updated_at DESC, rowid DESC")
            return [dict(row) for row in rows]

    def get_chat(self, chat_id):
        with self._connect() as db, db:
            db.execute("BEGIN")
            return self._get_chat(db, chat_id)

    @staticmethod
    def _get_chat(db, chat_id):
        summary = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if summary is None:
            return None
        routes = defaultdict(dict)
        for row in db.execute(
            """SELECT routes.turn_id, routes.layer, routes.experts
               FROM routes JOIN turns ON turns.id = routes.turn_id
               WHERE turns.chat_id = ? AND turns.status = 'incomplete'
               ORDER BY routes.layer""",
            (chat_id,),
        ):
            routes[row["turn_id"]][str(row["layer"])] = {"experts": json.loads(row["experts"])}

        turns = []
        for row in db.execute(
            "SELECT id, prompt, reply, status, report FROM turns WHERE chat_id = ? ORDER BY id", (chat_id,)
        ):
            layers = routes.get(row["id"])
            report = json.loads(row["report"]) if row["report"] is not None else None
            if layers:
                report = {"layers": layers}
            turns.append({"prompt": row["prompt"], "reply": row["reply"], "status": row["status"], "report": report})
        return dict(summary, limits=json.loads(summary["limits"]), turns=turns)

    @staticmethod
    def _insert_chat(db, chat_id, source, prompt, limits):
        title = " ".join(prompt.split())[:80] or "Chat"
        db.execute(
            f"INSERT INTO chats (id, title, source, updated_at, limits) VALUES (?, ?, ?, {_NOW}, ?)",
            (chat_id, title, source, _pack(limits)),
        )

    def start(self, chat_id, source, prompt, limits):
        """Record a prompt before launching inference and return its turn ID."""
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            chat = db.execute("SELECT source FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if chat is None:
                self._insert_chat(db, chat_id, source, prompt, limits)
            elif chat["source"] != source:
                raise ValueError("Start a new chat to change the model source.")
            else:
                db.execute(f"UPDATE chats SET updated_at = {_NOW}, limits = ? WHERE id = ?", (_pack(limits), chat_id))
            turn = db.execute("INSERT INTO turns (chat_id, prompt) VALUES (?, ?)", (chat_id, prompt))
            return turn.lastrowid

    @staticmethod
    def _touch_chat(db, turn_id, saved):
        if saved.rowcount != 1:
            raise ValueError("The streamed chat turn is no longer open.")
        db.execute(f"UPDATE chats SET updated_at = {_NOW} WHERE id = (SELECT chat_id FROM turns WHERE id = ?)", (turn_id,))

    def add_delta(self, turn_id, text):
        with self._connect() as db, db:
            saved = db.execute(
                "UPDATE turns SET reply = reply || ? WHERE id = ? AND status = 'incomplete'", (text, turn_id)
            )
            self._touch_chat(db, turn_id, saved)

    def set_route(self, turn_id, layer, experts):
        with self._connect() as db, db:
            saved = db.execute(
                """INSERT INTO routes (turn_id, layer, experts)
                   SELECT id, ?, ? FROM turns WHERE id = ? AND status = 'incomplete'
                   ON CONFLICT (turn_id, layer) DO UPDATE SET experts = excluded.experts""",
                (layer, _pack(experts), turn_id),
            )
            self._touch_chat(db, turn_id, saved)

    def finish(self, turn_id, report):
        with self._connect() as db, db:
            saved = db.execute(
                "UPDATE turns SET status = 'complete', report = ? WHERE id = ? AND status = 'incomplete'",
                (_pack(report), turn_id),
            )
            self._touch_chat(db, turn_id, saved)

    def import_chat(self, chat_id, source, turns, attempt, report, limits):
        """Import browser-only history once, even when the HTTP request is retried."""
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = self._get_chat(db, chat_id)
            if existing is not None:
                return existing
            title_prompt = turns[0]["prompt"] if turns else attempt["prompt"]
            self._insert_chat(db, chat_id, source, title_prompt, limits)
            db.executemany(
                "INSERT INTO turns (chat_id, prompt, reply, status, report) VALUES (?, ?, ?, 'complete', ?)",
                (
                    (chat_id, turn["prompt"], turn["reply"], _pack(report) if number == len(turns) - 1 else None)
                    for number, turn in enumerate(turns)
                ),
            )
            if attempt is not None:
                db.execute(
                    "INSERT INTO turns (chat_id, prompt, reply) VALUES (?, ?, ?)",
                    (chat_id, attempt["prompt"], attempt["reply"]),
                )
            return self._get_chat(db, chat_id)

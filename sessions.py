"""Bounded session history shared by Flask workers on a single host."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SESSION_AGE = 24 * 3600


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


class Sessions:
    def __init__(self, path, capacity=500, history_limit=50):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.history_limit = history_limit
        if min(capacity, history_limit) < 1:
            raise ValueError("Session capacity and retained history must be positive")
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, created REAL NOT NULL, active REAL NOT NULL,
                turns INTEGER NOT NULL DEFAULT 0, history TEXT NOT NULL DEFAULT '[]'
            )""")

    @contextmanager
    def connection(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def get(self, sid):
        with self.connection() as db:
            return db.execute("SELECT * FROM sessions WHERE id=? AND active>?",
                              (sid, time.time() - SESSION_AGE)).fetchone()

    def create(self):
        now = time.time()
        sid = str(uuid.uuid4())
        with self.connection(write=True) as db:
            db.execute("DELETE FROM sessions WHERE active<=?", (now - SESSION_AGE,))
            db.execute("""DELETE FROM sessions WHERE id IN
                       (SELECT id FROM sessions ORDER BY active DESC, id LIMIT -1 OFFSET ?)""",
                       (self.capacity - 1,))
            db.execute("INSERT INTO sessions(id,created,active) VALUES(?,?,?)", (sid, now, now))
            return db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()

    def append(self, session, query, answer, sources):
        now = time.time()
        history = json.loads(session["history"])
        history.append(dict(query=query, response=answer, timestamp=stamp(now), sources=sources))
        with self.connection(write=True) as db:
            changed = db.execute("""UPDATE sessions SET history=?, active=?, turns=turns+1
                                 WHERE id=? AND turns=? AND active>?""",
                                 (json.dumps(history[-self.history_limit:]), now, session["id"],
                                  session["turns"], now - SESSION_AGE))
            return changed.rowcount == 1

    def delete(self, sid):
        with self.connection(write=True) as db:
            return db.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount == 1

    def count(self):
        with self.connection() as db:
            return db.execute("SELECT COUNT(*) FROM sessions WHERE active>?",
                              (time.time() - SESSION_AGE,)).fetchone()[0]

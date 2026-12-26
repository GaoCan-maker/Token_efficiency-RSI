"""Durable per-call accounting. A response and its bill are committed together."""

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


class BudgetStop(Exception):
    """The run cannot safely issue a further call."""


class GradingError(RuntimeError):
    """Invalid measurement. Never publish a zero or silently rerun the paid agent."""


def slug(s):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,72}", s):
        raise ValueError(f"invalid identifier {s!r}")
    return s


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def tree(path):
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink in input: {p.name}")
        if p.is_file():
            h.update(
                p.relative_to(path).as_posix().encode()
                + b"\0"
                + hashlib.sha256(p.read_bytes()).digest()
            )
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def write(path, data, locked=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    if locked and path.exists():
        if encode(read(path)) != encode(data):
            raise ValueError(f"Cannot change locked input {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False) as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def serialized(fn):
    """Keep a SQLite transaction on one thread. Never hold this lock during HTTP."""

    @wraps(fn)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)

    return guarded


class Ledger:
    def __init__(self, path, limit=None):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("positive budget required")
        self.limit = limit
        self._lock = threading.RLock()
        self._active = set()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls (
            k TEXT PRIMARY KEY, stage TEXT, request TEXT, response TEXT,
            input INT, output INT, cached INT, model TEXT, request_id TEXT, reasoning INT)""")
        if "reasoning" not in {r[1] for r in self.db.execute("PRAGMA table_info(calls)")}:
            self.db.execute("ALTER TABLE calls ADD COLUMN reasoning INT")
        self.db.execute("CREATE INDEX IF NOT EXISTS pending_calls ON calls(k) WHERE input IS NULL")
        self.db.commit()

    @property
    @serialized
    def total(self):
        return self.db.execute("SELECT coalesce(sum(input+output),0) FROM calls").fetchone()[0]

    @property
    def exhausted(self):
        return self.limit is not None and self.total >= self.limit

    @serialized
    def usage(self):
        # Both cached and reasoning are subsets, already counted in input and output.
        rows = self.db.execute("""SELECT stage,count(*),sum(input),sum(output),sum(cached),
             CASE WHEN count(reasoning)=count(*) THEN sum(reasoning) END
             FROM calls WHERE input IS NOT NULL GROUP BY stage""")
        return {
            s: dict(calls=n, input=i, output=o, cached=c, reasoning=r, tokens=i + o)
            for s, n, i, o, c, r in rows
        }

    @serialized
    def pending(self):
        """Unresolved charges only. A process restart loses the in-memory active set."""
        return [
            k
            for (k,) in self.db.execute("SELECT k FROM calls WHERE input IS NULL")
            if k not in self._active
        ]

    @contextmanager
    def in_flight(self, k, stage, request):
        with self._lock:
            self.start(k, stage, request)
            self._active.add(k)
        try:
            yield
        finally:
            with self._lock:
                self._active.remove(k)

    @serialized
    def recorded(self, k, request):
        rec = self.db.execute("SELECT request,response,input FROM calls WHERE k=?", (k,)).fetchone()
        if rec is None:
            return None
        if rec[0] != fingerprint(request):
            raise RuntimeError(f"Changed request on resume: {k}")
        if rec[2] is None:
            raise RuntimeError(f"Unconfirmed API usage: {k}. Reconcile before retry.")
        return json.loads(rec[1])

    @serialized
    def start(self, k, stage, request):
        if k in self._active or (self._active and self.limit is not None):
            raise RuntimeError("duplicate call or concurrent budgeted request")
        if self.pending():
            raise RuntimeError("Unconfirmed API usage, see pending calls")
        if self.exhausted:
            raise BudgetStop
        with self.db:
            self.db.execute(
                "INSERT INTO calls(k,stage,request) VALUES (?,?,?)",
                (k, stage, fingerprint(request)),
            )

    @serialized
    def finish(self, k, reply):
        u = reply["usage"]
        i, o = u["prompt_tokens"], u["completion_tokens"]
        c = (
            u.get(
                "prompt_cache_hit_tokens",
                (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            )
            or 0
        )
        if any(type(x) is not int or x < 0 for x in (i, o, c)) or c > i or i + o == 0:
            raise ValueError("invalid token usage")
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= o):
            raise ValueError("invalid reasoning token usage")
        with self.db:
            row = self.db.execute(
                """UPDATE calls SET response=?,input=?,output=?,cached=?,model=?,request_id=?,reasoning=?
                    WHERE k=? AND input IS NULL""",
                (encode(reply), i, o, c, reply.get("model"), reply.get("id"), reasoning, k),
            )
            if row.rowcount != 1:
                raise RuntimeError("unregistered or already charged call")

    @serialized
    def cancel_unbilled(self, k):
        with self.db:
            self.db.execute("DELETE FROM calls WHERE k=? AND input IS NULL", (k,))

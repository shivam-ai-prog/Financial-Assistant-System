"""
vectorstore.py - where the chunk VECTORS live.

SQLite (data/filings_index.db) stays the source of truth for filings, sections, chunk text AND a copy of every
vector.  ChromaDB is the vector database on top of it: it searches with metadata filters (company, form, section,
fiscal year, filing).  Because SQLite keeps the vectors, the Chroma index can always be rebuilt without re-embedding.

Chroma is always used.  Settings (all optional, in .env):
  CHROMA_PATH=./data/chroma     folder of the embedded database (default: <DATA_DIR>/chroma)
  CHROMA_PATH=:memory:          tests
  CHROMA_HOST / CHROMA_PORT     use a running Chroma server instead of the embedded one (needed if app.py and
                                admin.py must be open at the same time)
  CHROMA_COLLECTION             collection name (default filings_chunks)

Resilience: if Chroma fails, searches use the vectors stored in SQLite (numpy, in memory) for 60 seconds and
`sync()` repairs the index afterwards.  A failed index write never loses data - the filing is already in SQLite.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("financial_assistant")

COLLECTION = os.getenv("CHROMA_COLLECTION", "filings_chunks")
BATCH = 500


@dataclass
class VecRow:
    uid: str
    vector: np.ndarray
    payload: dict


# ───────────────────────── reading from SQLite (lazy import: model imports this module) ─────────────────────────
def _db():
    import model

    return model.db()


def _sqlite_counts() -> dict[str, int]:
    """accession_no -> number of chunks stored in SQLite."""
    with _db() as c:
        rows = c.execute("""SELECT f.accession_no a, COUNT(ch.id) n FROM filings f
                            LEFT JOIN chunks ch ON ch.filing_id = f.id GROUP BY f.id""").fetchall()
    return {r["a"]: int(r["n"]) for r in rows}


def _rows_for_filing(accession_no: str) -> list[VecRow]:
    with _db() as c:
        rows = c.execute("""SELECT ch.uid, ch.section, ch.element_type, ch.page, ch.chunk_idx, ch.embedding,
                                   f.ticker, f.form_type, f.fiscal_year, f.filing_date, f.accession_no
                            FROM chunks ch JOIN filings f ON f.id = ch.filing_id
                            WHERE f.accession_no = ?""", (accession_no,)).fetchall()
    out = []
    for r in rows:
        out.append(VecRow(
            uid=r["uid"], vector=np.frombuffer(r["embedding"], dtype=np.float32),
            payload={"uid": r["uid"], "ticker": r["ticker"], "form_type": r["form_type"],
                     "fiscal_year": r["fiscal_year"], "section": r["section"], "element_type": r["element_type"],
                     "page": r["page"], "chunk_idx": r["chunk_idx"], "filing_date": r["filing_date"],
                     "accession_no": r["accession_no"]}))
    return out


# ═════════════════════════ fallback: vectors read from SQLite and searched in memory (numpy) ═════════════════════════
class SqliteBackend:
    name = "sqlite"

    def __init__(self):
        self._cache: dict = {}
        self._lock = threading.Lock()

    def count(self, accession_no: str | None = None) -> int:
        counts = _sqlite_counts()
        return counts.get(accession_no, 0) if accession_no else sum(counts.values())

    @staticmethod
    def _signature() -> tuple:
        with _db() as c:
            r = c.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
        return (r[0], r[1])

    def _load(self, ticker, form_types, fiscal_year) -> dict:
        key = (ticker, tuple(sorted(form_types)) if form_types else None, fiscal_year)
        sig = self._signature()
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit["sig"] == sig:
                return hit
        sql = """SELECT ch.uid, ch.section, f.accession_no, ch.embedding
                 FROM chunks ch JOIN filings f ON f.id = ch.filing_id WHERE 1=1"""
        params: list = []
        if ticker:
            sql += " AND f.ticker=?"
            params.append(ticker)
        if form_types:
            sql += f" AND f.form_type IN ({','.join('?' * len(form_types))})"
            params += list(form_types)
        if fiscal_year:
            sql += " AND f.fiscal_year=?"
            params.append(fiscal_year)
        with _db() as c:
            rows = c.execute(sql, params).fetchall()
        entry = {"sig": sig, "uids": [r["uid"] for r in rows], "sections": [r["section"] for r in rows],
                 "acc": [r["accession_no"] for r in rows],
                 "matrix": (np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                            if rows else None)}
        with self._lock:
            self._cache[key] = entry
        return entry

    def search(self, qvec, *, ticker=None, form_types=None, fiscal_year=None, sections=None,
               accession_nos=None, limit=40) -> list[tuple[str, float]]:
        e = self._load(ticker, form_types, fiscal_year)
        if e["matrix"] is None:
            return []
        sims = e["matrix"] @ np.asarray(qvec, dtype=np.float32)
        mask = np.ones(len(sims), dtype=bool)
        if sections:
            allowed = set(sections)
            mask &= np.array([s in allowed for s in e["sections"]])
        if accession_nos:
            allowed_acc = set(accession_nos)
            mask &= np.array([a in allowed_acc for a in e["acc"]])
        idx = np.flatnonzero(mask)
        if not len(idx):
            return []
        order = idx[np.argsort(-sims[idx])[:limit]]
        return [(e["uids"][i], float(sims[i])) for i in order]


# ═════════════════════════════════════════ ChromaDB ═════════════════════════════════════════
class ChromaBackend:
    name = "chroma"

    def __init__(self, path: str | None = None, host: str | None = None, port: int | None = None):
        import chromadb

        if host:
            self.client = chromadb.HttpClient(host=host, port=port or 8000)
            self.where = f"{host}:{port or 8000}"
        elif path == ":memory:":
            self.client = chromadb.EphemeralClient()
            self.where = "memory"
        else:
            if not path:
                import model

                path = str(Path(model.DATA_DIR) / "chroma")
            os.makedirs(path, exist_ok=True)
            self.client = chromadb.PersistentClient(path=path)
            self.where = path
        self.client.heartbeat()  # fail fast if the server is unreachable
        self._col = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    # ---- helpers ----
    def _collection(self, dim: int | None = None):
        """The collection. With `dim`, create it (or recreate it if EMBED_MODEL changed the vector size)."""
        with self._lock:
            if self._col is not None and (dim is None or self._dim == dim):
                return self._col
            existing = None
            try:
                existing = self.client.get_collection(COLLECTION)
            except Exception:
                existing = None
            if existing is not None:
                have = (existing.metadata or {}).get("dim")
                if dim is not None and have is not None and int(have) != int(dim):
                    log.warning("Chroma collection has dimension %s but vectors are %s - recreating it", have, dim)
                    self.client.delete_collection(COLLECTION)  # derived data: rebuilt from SQLite
                    existing = None
            if existing is None:
                if dim is None:
                    return None
                existing = self.client.create_collection(
                    COLLECTION, metadata={"hnsw:space": "cosine", "dim": int(dim)})
            self._col, self._dim = existing, (dim or (existing.metadata or {}).get("dim"))
            return self._col

    @staticmethod
    def _where(ticker=None, form_types=None, fiscal_year=None, sections=None, accession_nos=None, accession_no=None):
        conds = []
        if ticker:
            conds.append({"ticker": ticker})
        if form_types:
            conds.append({"form_type": {"$in": list(form_types)}})
        if fiscal_year:
            conds.append({"fiscal_year": int(fiscal_year)})
        if sections:
            conds.append({"section": {"$in": list(sections)}})
        if accession_nos:
            conds.append({"accession_no": {"$in": list(accession_nos)}})
        if accession_no:
            conds.append({"accession_no": accession_no})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    @staticmethod
    def _meta(payload: dict) -> dict:
        # Chroma metadata may not hold None
        return {k: v for k, v in payload.items() if v is not None}

    # ---- API ----
    def upsert(self, rows: list[VecRow]) -> None:
        if not rows:
            return
        col = self._collection(len(rows[0].vector))
        for i in range(0, len(rows), BATCH):
            part = rows[i:i + BATCH]
            col.upsert(ids=[r.uid for r in part],
                       embeddings=[np.asarray(r.vector, dtype=np.float32).tolist() for r in part],
                       metadatas=[self._meta(r.payload) for r in part])

    def delete_filing(self, accession_no: str) -> None:
        col = self._collection()
        if col is not None:
            col.delete(where=self._where(accession_no=accession_no))

    def count(self, accession_no: str | None = None) -> int:
        col = self._collection()
        if col is None:
            return 0
        if not accession_no:
            return int(col.count())
        return len(col.get(where=self._where(accession_no=accession_no), include=[])["ids"])

    def accessions(self) -> dict[str, int]:
        out: dict[str, int] = {}
        col = self._collection()
        if col is None:
            return out
        offset = 0
        while True:
            got = col.get(limit=5000, offset=offset, include=["metadatas"])
            metas = got.get("metadatas") or []
            for m in metas:
                a = (m or {}).get("accession_no")
                if a:
                    out[a] = out.get(a, 0) + 1
            if len(metas) < 5000:
                return out
            offset += 5000

    def search(self, qvec, *, ticker=None, form_types=None, fiscal_year=None, sections=None,
               accession_nos=None, limit=40) -> list[tuple[str, float]]:
        col = self._collection()
        if col is None:
            return []
        total = int(col.count())
        if not total:
            return []
        res = col.query(query_embeddings=[np.asarray(qvec, dtype=np.float32).tolist()],
                        n_results=min(limit, total), include=["distances"],
                        where=self._where(ticker, form_types, fiscal_year, sections, accession_nos))
        ids = (res.get("ids") or [[]])[0]
        dist = (res.get("distances") or [[]])[0]
        return [(u, 1.0 - float(d)) for u, d in zip(ids, dist)]  # cosine distance -> similarity

    def status(self) -> dict:
        try:
            return {"backend": "chroma", "ok": True,
                    "detail": f"{self.where} - collection '{COLLECTION}', {self.count()} vectors"}
        except Exception as e:
            return {"backend": "chroma", "ok": False, "detail": f"{self.where}: {e}"}


# ═════════════════════════════════════════ selection, fallback, sync ═════════════════════════════════════════
_lock = threading.Lock()
_backend = None
_fallback = SqliteBackend()
_down_until = 0.0          # after a failure, use the SQLite fallback until this time (seconds since epoch)
_last_error = ""
_synced_sig = None


def _build_backend():
    host = (os.getenv("CHROMA_HOST") or "").strip() or None
    port = int(os.getenv("CHROMA_PORT") or 8000)
    path = (os.getenv("CHROMA_PATH") or "").strip() or None
    return ChromaBackend(path=path, host=host, port=port)


def get_backend():
    global _backend, _last_error
    with _lock:
        if _backend is None:
            try:
                _backend = _build_backend()
                log.info("Vector backend: chroma (%s)", _backend.where)
            except Exception as e:  # never stop the app because the vector DB is unavailable
                _last_error = f"{type(e).__name__}: {e}"
                log.warning("ChromaDB unavailable (%s) - using SQLite vectors", _last_error)
                _backend = _fallback
        return _backend


def reset_backend() -> None:
    """Forget the chosen backend (used by tests and after changing settings)."""
    global _backend, _down_until, _synced_sig, _last_error
    with _lock:
        if _backend is not None and _backend is not _fallback:
            try:  # an in-memory Chroma is shared inside the process: start clean
                if getattr(_backend, "where", "") == "memory":
                    _backend.client.delete_collection(COLLECTION)
            except Exception:
                pass
        _backend, _down_until, _synced_sig, _last_error = None, 0.0, None, ""
        _fallback._cache.clear()


def _mark_down(err: Exception) -> None:
    global _down_until, _last_error
    _last_error = f"{type(err).__name__}: {err}"
    _down_until = time.time() + 60
    log.warning("Vector database error (%s) - using SQLite vectors for 60 s", _last_error)


def search(qvec, **filters) -> list[tuple[str, float]]:
    """Dense search with metadata filters. Falls back to the SQLite vectors if Chroma fails."""
    be = get_backend()
    if be is not _fallback and time.time() >= _down_until:
        try:
            ensure_synced()
            return be.search(qvec, **filters)
        except Exception as e:
            _mark_down(e)
    return _fallback.search(qvec, **filters)


def index_filing(accession_no: str) -> int:
    """(Re)write one filing's vectors into Chroma. Safe to call any time; best effort."""
    be = get_backend()
    if be is _fallback:
        return 0
    try:
        rows = _rows_for_filing(accession_no)
        be.delete_filing(accession_no)  # drop points of an earlier version of this filing
        be.upsert(rows)
        return len(rows)
    except Exception as e:
        _mark_down(e)
        return 0


def delete_filing(accession_no: str) -> None:
    be = get_backend()
    if be is _fallback:
        return
    try:
        be.delete_filing(accession_no)
    except Exception as e:
        _mark_down(e)


def sync(force: bool = False) -> dict:
    """Make Chroma match SQLite: add missing filings, fix wrong counts, remove deleted filings."""
    global _synced_sig, _down_until
    be = get_backend()
    report = {"backend": be.name, "indexed": [], "removed": [], "ok": True}
    if be is _fallback:  # try to reconnect (the app may have started while Chroma was unavailable)
        reset_backend()
        be = get_backend()
        report["backend"] = be.name
        if be is _fallback:
            report["ok"] = False
            report["error"] = _last_error or "ChromaDB unavailable"
            return report
    try:
        want = _sqlite_counts()
        have = be.accessions()
        for acc, n in want.items():
            if n and (force or have.get(acc, 0) != n):
                report["indexed"].append((acc, index_filing(acc)))
        for acc in have:
            if acc not in want:
                be.delete_filing(acc)
                report["removed"].append(acc)
        _synced_sig = _SIG()
        _down_until = 0.0
    except Exception as e:
        _mark_down(e)
        report["ok"] = False
        report["error"] = str(e)
    return report


def _SIG():
    return SqliteBackend._signature()


def ensure_synced() -> None:
    """Cheap check done before searching: if SQLite changed since the last check, compare totals and repair."""
    global _synced_sig
    sig = _SIG()
    if sig == _synced_sig:
        return
    be = get_backend()
    if be is _fallback:
        return
    if be.count() != sig[0]:
        sync()
    _synced_sig = sig


def status() -> dict:
    be = get_backend()
    st = be.status() if be is not _fallback else {
        "backend": "sqlite-fallback", "ok": False,
        "detail": "ChromaDB unavailable - searching the vectors stored in SQLite"}
    st["sqlite_chunks"] = SqliteBackend().count()
    st["fallback_active"] = be is _fallback or time.time() < _down_until
    if _last_error:
        st["last_error"] = _last_error
    return st


def per_filing_report() -> list[dict]:
    """SQLite chunk count vs Chroma count for every filing (admin view)."""
    want = _sqlite_counts()
    try:
        have = get_backend().accessions() if get_backend() is not _fallback else {}
    except Exception as e:
        _mark_down(e)
        have = {}
    return [{"accession_no": a, "sqlite_chunks": n, "indexed_chunks": have.get(a, 0),
             "in_sync": have.get(a, 0) == n} for a, n in sorted(want.items())]

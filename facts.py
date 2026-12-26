"""facts.py - every number comes from the SEC's structured XBRL data, stored once per filing in the `facts` table.

What it does
  * downloads (and caches) the company's XBRL "companyfacts" and "submissions" from data.sec.gov (the SEC's own API)
  * for each stored 10-K / 10-Q, keeps EVERY standard (us-gaap) monetary fact of the filing's periods - no whitelist of
    labels or tags, so any industry works - and records each company's SIC industry code and fiscal-year end
  * checks each value against the filing text (flag `verified`); metrics.py only trusts verified or unchecked values

Periods are found by date and length (about 365 days = year, about 91 days = quarter), so 52/53-week years and any
fiscal-year end work. Segment/dimension facts are not in companyfacts, so a segment can never be mistaken for a total.
Nothing here is sector-specific; what a metric means for an industry is decided in metrics.py from the data present.
Never raises: no network / no data -> the filing simply has no facts.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import date, datetime
from pathlib import Path

import model

log = logging.getLogger("facts")
FACTS_VERSION = 8            # bump to re-read every stored filing once

_DDL = """
CREATE TABLE IF NOT EXISTS facts (
    filing_id INTEGER NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    concept   TEXT NOT NULL,          -- us-gaap concept name, e.g. Revenues
    period    TEXT NOT NULL,          -- annual: FY2025   quarterly: 2026-07
    value     REAL NOT NULL,          -- USD and shares in millions; per-share amounts and ratios as reported
    unit      TEXT NOT NULL DEFAULT 'USD',   -- USD | USD/shares | shares | pure
    flow      INTEGER NOT NULL DEFAULT 0,    -- 1 = flow over the period (revenue, profit), 0 = balance at period end
    is_prior  INTEGER NOT NULL,       -- 0 = the filing's own period, 1 = comparison period
    verified  INTEGER,                -- 1 = value printed in the filing text, 0 = not found, NULL = text not available
    PRIMARY KEY (filing_id, concept, period)
);
CREATE INDEX IF NOT EXISTS idx_facts_concept ON facts(concept);
CREATE TABLE IF NOT EXISTS facts_done (filing_id INTEGER PRIMARY KEY REFERENCES filings(id) ON DELETE CASCADE,
                                       ingested_at TEXT NOT NULL, n INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS company_profile (ticker TEXT PRIMARY KEY, cik INTEGER, name TEXT, sic TEXT,
                                            sic_desc TEXT, fye TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS facts_meta (k TEXT PRIMARY KEY, v TEXT);
"""


def init() -> None:
    with model.db() as c:
        c.executescript(_DDL)
        try:                                            # databases made before units were stored
            c.execute("ALTER TABLE facts ADD COLUMN unit TEXT NOT NULL DEFAULT 'USD'")
        except Exception:
            pass
        try:                                            # databases made before the flow flag
            c.execute("ALTER TABLE facts ADD COLUMN flow INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass
        r = c.execute("SELECT v FROM facts_meta WHERE k='version'").fetchone()
        if not r or r["v"] != str(FACTS_VERSION):
            c.execute("DELETE FROM facts_done")
            c.execute("INSERT OR REPLACE INTO facts_meta(k, v) VALUES ('version', ?)", (str(FACTS_VERSION),))


init()

# ════════════════════════════════════════════════════════════════════
# 1. SEC ACCESS (cached on disk)
# ════════════════════════════════════════════════════════════════════
_CACHE_TTL = 3600
_cik_map: dict[str, int] | None = None


def _cache_dir() -> Path:
    p = Path(os.environ.get("DATA_DIR") or (Path(__file__).resolve().parent / "data")) / "xbrl_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _get_json(url: str):
    import requests
    ua = os.environ.get("EDGAR_IDENTITY", "").strip()
    if not ua:
        raise RuntimeError("EDGAR_IDENTITY is not set (the SEC requires a contact in the User-Agent)")
    r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=40)
    r.raise_for_status()
    return r.json()


def cik_for(ticker: str) -> int | None:
    global _cik_map
    if _cik_map is None:
        f = _cache_dir() / "company_tickers.json"
        data = None
        if f.exists() and time.time() - f.stat().st_mtime < 7 * 86400:
            data = json.loads(f.read_text(encoding="utf-8"))
        else:
            try:
                data = _get_json("https://www.sec.gov/files/company_tickers.json")
                f.write_text(json.dumps(data), encoding="utf-8")
            except Exception as e:
                log.warning("ticker list unavailable (%s)", e)
                if f.exists():
                    data = json.loads(f.read_text(encoding="utf-8"))
        _cik_map = {v["ticker"].upper(): int(v["cik_str"]) for v in (data or {}).values()}
    return _cik_map.get(ticker.upper()) or _cik_map.get(ticker.upper().replace(".", "-"))


def _norm_acc(a: str | None) -> str:
    """Digits of a real 18-digit SEC accession number; anything else (PDF-sourced rows) -> '' = match by period."""
    d = re.sub(r"\D", "", a or "")
    return d if len(d) == 18 else ""


def _cached_fetch(name: str, url: str, fresh_if) -> dict | None:
    f = _cache_dir() / name
    cached = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if cached and (fresh_if(cached) or time.time() - f.stat().st_mtime < _CACHE_TTL):
        return cached
    try:
        data = _get_json(url)
        f.write_text(json.dumps(data), encoding="utf-8")
        return data
    except Exception as e:
        log.warning("SEC data unavailable (%s)%s", e, " - using cache" if cached else "")
        return cached


def fetch_facts(ticker: str, accession_no: str | None = None) -> dict | None:
    """companyfacts JSON (None when unavailable). Isolated so tests can replace it."""
    cik = cik_for(ticker)
    if not cik:
        return None
    acc = _norm_acc(accession_no)
    return _cached_fetch(f"CIK{cik:010d}.json", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                         lambda d: bool(acc) and _has_accession(d, acc))


def fetch_submissions(ticker: str) -> dict | None:
    cik = cik_for(ticker)
    if not cik:
        return None
    return _cached_fetch(f"SUB{cik:010d}.json", f"https://data.sec.gov/submissions/CIK{cik:010d}.json", lambda d: False)


def _has_accession(facts: dict, acc: str) -> bool:
    for concept in ((facts.get("facts") or {}).get("us-gaap") or {}).values():
        for rows in (concept.get("units") or {}).values():
            if any(_norm_acc(r.get("accn")) == acc for r in rows[-300:]):
                return True
    return False


def save_profile(ticker: str, sub: dict | None) -> None:
    if not sub:
        return
    with model.db() as c:
        c.execute("INSERT OR REPLACE INTO company_profile(ticker, cik, name, sic, sic_desc, fye, updated) VALUES (?,?,?,?,?,?,?)",
                  (ticker.upper(), int(sub.get("cik") or 0), sub.get("name"), str(sub.get("sic") or ""),
                   sub.get("sicDescription"), sub.get("fiscalYearEnd"), datetime.utcnow().isoformat()))


def profile(ticker: str) -> dict:
    with model.db() as c:
        r = c.execute("SELECT * FROM company_profile WHERE ticker=?", (ticker.upper(),)).fetchone()
    return dict(r) if r else {}


# ════════════════════════════════════════════════════════════════════
# 2. PICKING THE FILING'S FACTS FROM companyfacts
# ════════════════════════════════════════════════════════════════════
YEAR, QUARTER = (340, 380), (80, 100)           # day-length windows; 52/53-week years and 13/14-week quarters fit


def _d(s: str | None) -> date | None:
    try:
        return datetime.strptime((s or "")[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _shift(d: date, days: int) -> date:
    return date.fromordinal(d.toordinal() + days)


def _usd(node: dict) -> list[dict]:
    return (node.get("units") or {}).get("USD") or []


UNITS = ("USD", "USD/shares", "shares", "pure")            # money, per-share amounts (EPS), share counts, ratios (e.g. CET1)


def _own_end(gaap: dict, acc: str, period_end: str | None) -> date | None:
    """The filing's period-end date: the stored one checked against the SEC data, else the filing's latest period."""
    pe = (period_end or "")[:10]
    if acc and not any(_norm_acc(r.get("accn")) == acc for t in ("Assets", "Revenues", "NetIncomeLoss") for r in _usd(gaap.get(t, {}))):
        acc = ""
    ends: dict[date, int] = {}
    for node in gaap.values():
        for r in _usd(node)[-60:]:
            e = _d(r.get("end"))
            if e and ((acc and _norm_acc(r.get("accn")) == acc) or (not acc and pe and (r.get("end") or "").startswith(pe[:7]))):
                ends[e] = ends.get(e, 0) + 1
    if not ends:
        return None
    if len(pe) == 10 and _d(pe) in ends:
        return _d(pe)
    same = {e: n for e, n in ends.items() if len(pe) >= 7 and e.isoformat().startswith(pe[:7])}
    return max(same, key=same.get) if same else max(ends)


def _ytd_quarter(usd: list[dict], lo: date, hi: date, acc: str) -> float | None:
    """Cash-flow lines in a 10-Q are year-to-date, and the fourth quarter appears only inside the annual figure. A quarter = the 6-month,
    9-month or 12-month figure minus the same fiscal year's figure up to the previous quarter (same start date, ending about 3 months
    earlier). None when either is missing."""
    ytd = [r for r in usd if "val" in r and _d(r.get("start")) and _d(r.get("end")) and lo <= _d(r["end"]) <= hi
           and (150 <= (_d(r["end"]) - _d(r["start"])).days <= 200 or 240 <= (_d(r["end"]) - _d(r["start"])).days <= 290
                or 340 <= (_d(r["end"]) - _d(r["start"])).days <= 380)]
    if not ytd:
        return None
    top = max(ytd, key=lambda r: (_d(r["end"]), r.get("filed") or ""))
    s0, e0 = _d(top["start"]), _d(top["end"])
    prev = [r for r in usd if "val" in r and _d(r.get("start")) == s0 and _d(r.get("end")) and 80 <= (e0 - _d(r["end"])).days <= 100]
    if not prev:
        return None
    pv = max(prev, key=lambda r: r.get("filed") or "")
    return float(top["val"]) - float(pv["val"])


def _best(rows: list[dict], acc: str) -> dict:
    own = [r for r in rows if acc and _norm_acc(r.get("accn")) == acc]
    return max(own or rows, key=lambda r: r.get("filed") or "")


def _numbers_in(text: str) -> set[int]:
    out: set[int] = set()
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            out.add(int(round(float(m.group(0).replace(",", "")))))
        except ValueError:
            pass
    return out


def _decimals_in(text: str) -> set[float]:
    out: set[float] = set()
    for m in re.finditer(r"\d[\d,]*\.\d+", text or ""):
        try:
            out.add(round(float(m.group(0).replace(",", "")), 2))
        except ValueError:
            pass
    return out


def _printed_other(v: float, unit: str, decs: set[float]) -> bool:
    """Per-share amounts and ratios are printed with decimals: EPS as 2.46, a ratio of 0.153 as 15.3 (percent)."""
    x = abs(v) * (100.0 if unit == "pure" else 1.0)
    cands = {round(x, 2), round(x, 1), round(x + 0.01, 2), round(x - 0.01, 2), round(x + 0.1, 1), round(x - 0.1, 1)}
    return any(c in decs for c in cands)


def _printed(usd: float, nums: set[int]) -> bool:
    v = abs(usd)
    for scale in (1e6, 1e3, 1.0):
        x = round(v / scale)
        if x >= 1 and any(c in nums for c in (x - 1, x, x + 1)):
            return True
    return False


_CF_PREFIX = ("Payments", "Proceeds", "IncreaseDecrease", "NetCashProvided", "Repayments")
_DEI = (("EntityPublicFloat", "USD"), ("EntityCommonStockSharesOutstanding", "shares"))


def _split_factor(gaap: dict, accn: str, annual: bool, cover: float) -> float:
    """Cover pages show the share count as filed, so a later stock split leaves older years on another scale (10 for 1 makes 2.5B
    shares look like 0.25B). The company's diluted weighted share count for the same period, as restated in the newest filing,
    is on today's scale: when the cover count differs from it by a whole-number factor, the cover count is rescaled by that factor."""
    rows_ = (((gaap.get("WeightedAverageNumberOfDilutedSharesOutstanding") or {}).get("units") or {}).get("shares")) or []
    lo, hi = (340, 380) if annual else (80, 100)
    mine = None
    for r in rows_:
        if _norm_acc(r.get("accn")) == accn and r.get("start") and r.get("end"):
            try:
                d = (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days
            except ValueError:
                continue
            if lo <= d <= hi and (mine is None or r["end"] > mine["end"]):
                mine = r
    if mine is None or not cover:
        return 1.0
    best = None
    for r in rows_:
        if r.get("end") == mine["end"] and r.get("start") == mine.get("start") and "val" in r and (best is None or r.get("filed", "") > best.get("filed", "")):
            best = r
    if best is None or not best["val"]:
        return 1.0
    ratio = float(best["val"]) / cover
    for q in (ratio, 1.0 / ratio):
        n = round(q)
        if n >= 2 and abs(q - n) / n < 0.06:
            return float(n) if q is ratio else 1.0 / n
    return 1.0


def _dei_rows(filing: dict, companyfacts: dict, form: str, acc: str, own_key: str, fy: int | None) -> list[tuple]:
    """Cover-page facts: the market value of the shares held by non-affiliates (10-K only, measured at the end of the second fiscal
    quarter) and the number of shares outstanding on the cover. A company with several share classes reports one number per class, so
    the share count is their sum. Annual figures go back four years; a 10-Q gives its own cover only."""
    dei = ((companyfacts or {}).get("facts") or {}).get("dei") or {}
    gaap_all = ((companyfacts or {}).get("facts") or {}).get("us-gaap") or {}
    out = []
    for concept, unit in _DEI:
        rows_ = ((dei.get(concept) or {}).get("units") or {}).get(unit) or []
        groups: dict[str, dict] = {}                                      # period key -> {end, vals}
        for r in rows_:
            if "val" not in r or not r.get("end"):
                continue
            if form == "10-K":
                if r.get("form") not in ("10-K", "10-K/A") or r.get("fy") is None or fy is None or not (fy - 4 <= int(r["fy"]) <= fy):
                    continue
                key = f"FY{int(r['fy'])}"
            else:
                if concept == "EntityPublicFloat" or not acc or _norm_acc(r.get("accn")) != acc:
                    continue
                key = own_key
            g = groups.setdefault(key, {"end": r["end"], "vals": set(), "accn": _norm_acc(r.get("accn"))})
            if r["end"] > g["end"]:
                g["end"], g["vals"], g["accn"] = r["end"], set(), _norm_acc(r.get("accn"))
            if r["end"] == g["end"]:
                g["vals"].add(float(r["val"]))
        for key, g in groups.items():
            raw = sum(g["vals"]) if unit == "shares" else max(g["vals"])
            if unit == "shares":
                try:
                    raw *= _split_factor(gaap_all, g["accn"], form == "10-K", raw)
                except Exception:
                    pass
            out.append((filing["id"], concept, key, raw / 1e6, 0 if key == own_key else 1, None, unit, 0))
    return out


def extract(filing: dict, texts: list[str] | None, companyfacts: dict) -> list[tuple]:
    """Rows (filing_id, concept, period, value, is_prior, verified, unit, flow) for one filing. [] when nothing matches."""
    form = filing["form_type"]
    gaap = ((companyfacts or {}).get("facts") or {}).get("us-gaap") or {}
    if form not in ("10-K", "10-Q") or not gaap:
        return []
    acc = _norm_acc(filing.get("accession_no"))
    end = _own_end(gaap, acc, filing.get("period_end"))
    if end is None:
        return []
    nums = _numbers_in("\n".join(texts)) if texts else None
    decs = _decimals_in("\n".join(texts)) if texts else None
    pe = filing.get("period_end") or end.isoformat()
    # Periods come from the SEC's full history for the company, not only from the columns this filing prints, so older years and
    # quarters are not left empty. check=True: the value is a column the filing itself prints and is verified against its text;
    # older periods are taken from the XBRL as originally filed (verified stays NULL, i.e. not checkable here).
    fy = None
    if form == "10-K":
        fy = filing.get("fiscal_year") or end.year
        flow = [(f"FY{fy - k}", int(k > 0), _shift(end, -round(365.25 * k)), 20, YEAR, k <= 2) for k in range(4)]
        stock = [(f"FY{fy - k}", int(k > 0), _shift(end, -round(365.25 * k)), 20, k <= 1) for k in range(5)]
    else:
        y, mo = pe[:4], pe[5:7]
        if not (y.isdigit() and mo.isdigit()):
            y, mo = str(end.year), f"{end.month:02d}"
        ym0 = int(y) * 12 + int(mo) - 1
        keys = [(f"{(ym0 - 3 * k) // 12}-{(ym0 - 3 * k) % 12 + 1:02d}", int(k > 0), _shift(end, -round(91.3125 * k)), 6 if k == 0 else 14)
                for k in range(8)]
        flow = [(p, pr, c, tol, QUARTER, k in (0, 4)) for k, (p, pr, c, tol) in enumerate(keys)]
        stock = [(p, pr, c, tol, k == 0) for k, (p, pr, c, tol) in enumerate(keys)]
    rows: dict[tuple[str, str], tuple] = {}
    for concept, node in gaap.items():
        for unit in UNITS:
            usd = (node.get("units") or {}).get(unit) or []
            if not usd:
                continue
            is_flow = any(r.get("start") for r in usd[:50])
            windows = list(flow) if is_flow else [(p, pr, c, tol, None, chk) for p, pr, c, tol, chk in stock]
            for pkey, prior, centre, tol, dur, check in windows:
                if (concept, pkey) in rows:
                    continue
                lo, hi = _shift(centre, -tol), _shift(centre, tol)
                cands = []
                for r in usd:
                    e = _d(r.get("end"))
                    if e is None or not (lo <= e <= hi) or "val" not in r:
                        continue
                    if dur is None:
                        if r.get("start"):
                            continue
                    else:
                        s_ = _d(r.get("start"))
                        if s_ is None or not (dur[0] <= (e - s_).days <= dur[1]):
                            continue
                    cands.append(r)
                derived = False
                if not cands:
                    raw = _ytd_quarter(usd, lo, hi, acc) if dur == QUARTER and unit == "USD" else None
                    if raw is None:
                        continue
                    derived = True                         # a quarter worked out as year-to-date minus the previous year-to-date
                else:
                    latest_end = max(_d(r["end"]) for r in cands)
                    top = _best([r for r in cands if _d(r["end"]) == latest_end], acc)
                    raw = float(top["val"])
                if unit in ("USD", "shares"):
                    val = raw / 1e6
                    ver = None if (nums is None or derived or not check or raw == 0) else int(_printed(raw, nums))      # a zero is printed as a dash: it cannot be looked up, so it stays unchecked
                else:
                    val = raw
                    ver = None if (decs is None or not check) else int(_printed_other(raw, unit, decs))
                rows[(concept, pkey)] = (filing["id"], concept, pkey, val, prior, ver, unit, int(is_flow))
    # Cash-flow lines (the taxonomy names them Payments..., Proceeds..., IncreaseDecrease..., NetCashProvided...). When the filing prints almost none of
    # them in the stored text (JPM's text has the income statement and balance sheet but not the cash-flow statement), the statement is not
    # covered: the lines cannot be checked, so they stay unchecked (NULL) instead of being rejected. When at least one is printed (GS), every
    # line is checked as usual and a mismatch still rejects it.
    cf = [(k_, r_) for k_, r_ in rows.items() if r_[5] is not None and k_[0].startswith(_CF_PREFIX)]
    if len({k_[0] for k_, _r in cf}) >= 3 and sum(1 for _k, r_ in cf if r_[5] == 1) < 0.25 * len(cf):     # a few lucky small-number matches do not count
        for k_, r_ in cf:
            rows[k_] = r_[:5] + (None,) + r_[6:]
    own_key = f"FY{fy}" if form == "10-K" else (flow[0][0] if flow else "")
    for r in _dei_rows(filing, companyfacts, form, acc, own_key, fy):
        rows.setdefault((r[1], r[2]), r)
    return list(rows.values())


# ════════════════════════════════════════════════════════════════════
# 3. STORING
# ════════════════════════════════════════════════════════════════════
def _texts(filing: dict) -> list[str]:
    out = []
    secs = model.get_sections(filing["accession_no"])
    if secs:
        out.append("\n".join(secs.values()))
    with model.db() as c:
        rows = c.execute("SELECT content FROM chunks WHERE filing_id=? AND element_type='Text' ORDER BY id", (filing["id"],)).fetchall()
    if rows:
        out.append("\n".join(r["content"] for r in rows))
    return out


def ensure_facts() -> int:
    """Read facts for every stored 10-K / 10-Q that has none yet (or was re-ingested). Returns the number of filings read."""
    with model.db() as c:
        done = {r["filing_id"]: r["ingested_at"] for r in c.execute("SELECT * FROM facts_done").fetchall()}
    n = 0
    seen_profile: set[str] = set()
    for f in model.list_filings():
        if f["form_type"] not in ("10-K", "10-Q") or done.get(f["id"]) == f["ingested_at"]:
            continue
        try:
            cf = fetch_facts(f["ticker"], f.get("accession_no"))
            if f["ticker"] not in seen_profile:
                save_profile(f["ticker"], fetch_submissions(f["ticker"]))
                seen_profile.add(f["ticker"])
            rows = extract(f, _texts(f), cf) if cf else []
        except Exception as e:
            log.warning("facts skipped for %s %s (%s)", f["ticker"], f["form_type"], e)
            continue
        with model.db() as c:
            c.execute("DELETE FROM facts WHERE filing_id=?", (f["id"],))
            c.executemany("INSERT OR REPLACE INTO facts(filing_id, concept, period, value, is_prior, verified, unit, flow) VALUES (?,?,?,?,?,?,?,?)", rows)
            c.execute("INSERT OR REPLACE INTO facts_done(filing_id, ingested_at, n) VALUES (?,?,?)", (f["id"], f["ingested_at"], len(rows)))
        n += 1
        log.info("facts: %s %s %s -> %d values", f["ticker"], f["form_type"], f["period_end"], len(rows))
    return n


def rebuild() -> int:
    with model.db() as c:
        c.execute("DELETE FROM facts_done")
        c.execute("DELETE FROM facts")
    return ensure_facts()


def drop_legacy() -> None:
    """Remove the derived tables of the old text extractor (metrics, metrics_done, metrics_meta). Safe: they were only a cache."""
    with model.db() as c:
        for t in ("metrics", "metrics_done", "metrics_meta"):
            c.execute(f"DROP TABLE IF EXISTS {t}")


if __name__ == "__main__":      # python -X utf8 facts.py [TICKER ...]   read facts for stored filings and print coverage
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    print(f"read {ensure_facts()} new filing(s)")
    import metrics
    want = [a.upper() for a in sys.argv[1:]]
    for basis in ("10-K", "10-Q"):
        with model.db() as c:
            rows = c.execute("SELECT f.ticker, COUNT(DISTINCT x.concept) n, SUM(x.unit!='USD') other FROM facts x JOIN filings f ON f.id=x.filing_id "
                             "WHERE f.form_type=? GROUP BY f.ticker", (basis,)).fetchall()
        for r in rows:
            if not want or r["ticker"] in want:
                p_ = profile(r["ticker"])
                print(f"{r['ticker']:6} {basis:5} concepts={r['n']:4} per-share/ratio/share facts={r['other'] or 0:4} sic={p_.get('sic') or '?'}")
"""xbrl_metrics.py - numbers straight from the SEC's structured XBRL data (replaces label-matching for headline metrics).

Why: every US filer tags each statement line with a standard concept (us-gaap:Revenues, us-gaap:Assets ...). The SEC
publishes them as JSON ("companyfacts"), so "Net sales" at Walmart and "Total revenues" at Exxon arrive under
the same family of tags, with exact values, exact period dates and the accession number of the filing that reported them.

Design rules (same as the rest of the project: code finds, calculates and verifies):
  * every metric has a priority list of tags; the choice is made PER PERIOD, so a company that changed tags over the
    years (SalesRevenueNet -> RevenueFromContractWithCustomer...) still gets a full history
  * periods are found by DURATION and DATE (about 365 days = year, about 91 days = quarter), never by labels; 52/53-week
    years and non-calendar fiscal years need no special cases
  * facts reported WITH dimensions (segments, products) are not in companyfacts, so a segment can never be mistaken
    for the total
  * every value must also appear in the stored filing text (scaled to millions / thousands / units, +-1 for rounding);
    a value that does not is dropped and the old text extractor / AI fallback gets the chance instead
  * no network, no data, an odd company -> returns [] and the existing pipeline runs unchanged; never raises
Output rows match analytics: (filing_id, ticker, form_type, metric, period_key, value_in_USD_millions, is_prior).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import date, datetime
from pathlib import Path

log = logging.getLogger("xbrl")

# ════════════════════════════════════════════════════════════════════
# 1. TAG MAP  (metric -> candidate us-gaap concepts, best first)
# ════════════════════════════════════════════════════════════════════
INCOME_TAGS: dict[str, list[str]] = {
    # "Revenues" is the company total; contract-revenue tags can exclude other income -> for revenue the LARGEST candidate wins
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "SalesRevenueServicesNet"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"],
    "gross_profit": ["GrossProfit"],
    "rnd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "sga": ["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"],
    "opex": ["OperatingExpenses", "CostsAndExpenses", "OperatingCostsAndExpenses"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
}
BALANCE_TAGS: dict[str, list[str]] = {
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
             "Cash"],
    "short_investments": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                          "OtherShortTermInvestments"],
    "inventory": ["InventoryNet", "InventoryFinishedGoodsNetOfReserves"],
    "total_current_assets": ["AssetsCurrent"],
    "total_assets": ["Assets"],
    "total_current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                       "LongTermNotesPayable", "ConvertibleNotesPayable", "SeniorNotesNoncurrent", "LongTermDebt"],
    "total_equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
CASHFLOW_TAGS: dict[str, list[str]] = {
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities",
                            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
    "depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                     "DepreciationAndAmortization", "Depreciation"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"],
}
_EQUITY_WITH_MINORITY = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"

# metrics that must be present for XBRL alone to be trusted for a filing (otherwise the text extractor also runs)
CORE = {"10-K": ("revenue", "net_income", "total_assets"), "10-Q": ("revenue", "net_income", "total_assets")}

# ════════════════════════════════════════════════════════════════════
# 2. FETCHING (SEC companyfacts, cached on disk)
# ════════════════════════════════════════════════════════════════════
_UA_ENV = "EDGAR_IDENTITY"          # "Your Name your@email.com" - the same value the project already uses for EDGAR
_CACHE_TTL = 3600                   # a cached file with the filing in it is used forever; otherwise refreshed at most hourly
_cik_map: dict[str, int] | None = None


def _cache_dir() -> Path:
    base = os.environ.get("DATA_DIR") or str(Path(__file__).resolve().parent / "data")
    p = Path(base) / "xbrl_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _http_get_json(url: str):
    import requests
    ua = os.environ.get(_UA_ENV, "").strip()
    if not ua:
        raise RuntimeError(f"{_UA_ENV} is not set (the SEC requires a contact in the User-Agent)")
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
                data = _http_get_json("https://www.sec.gov/files/company_tickers.json")
                f.write_text(json.dumps(data), encoding="utf-8")
            except Exception as e:
                log.warning("xbrl: ticker list unavailable (%s)", e)
                if f.exists():
                    data = json.loads(f.read_text(encoding="utf-8"))
        _cik_map = {v["ticker"].upper(): int(v["cik_str"]) for v in (data or {}).values()}
    return _cik_map.get(ticker.upper().replace(".", "-")) or _cik_map.get(ticker.upper())


def _norm_acc(a: str | None) -> str:
    return re.sub(r"\D", "", a or "")


def _has_accession(facts: dict, acc: str) -> bool:
    if not acc:
        return False
    for taxonomy in (facts.get("facts") or {}).values():
        for concept in taxonomy.values():
            for unit_rows in (concept.get("units") or {}).values():
                for r in unit_rows[-400:]:
                    if _norm_acc(r.get("accn")) == acc:
                        return True
    return False


def fetch_facts(ticker: str, accession_no: str | None = None) -> dict | None:
    """companyfacts JSON for a ticker (None when unavailable). Isolated so tests can replace it."""
    try:
        cik = cik_for(ticker)
        if not cik:
            return None
        f = _cache_dir() / f"CIK{cik:010d}.json"
        cached = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        acc = _norm_acc(accession_no)
        if cached and (_has_accession(cached, acc) or time.time() - f.stat().st_mtime < _CACHE_TTL):
            return cached
        try:
            fresh = _http_get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
            f.write_text(json.dumps(fresh), encoding="utf-8")
            return fresh
        except Exception as e:
            log.warning("xbrl: could not fetch facts for %s (%s)%s", ticker, e, " - using cache" if cached else "")
            return cached
    except Exception as e:
        log.warning("xbrl: facts unavailable for %s (%s)", ticker, e)
        return None


# ════════════════════════════════════════════════════════════════════
# 3. PICKING THE RIGHT FACTS
# ════════════════════════════════════════════════════════════════════
def _d(s: str | None) -> date | None:
    try:
        return datetime.strptime((s or "")[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _usd_rows(facts: dict, tag: str) -> list[dict]:
    node = ((facts.get("facts") or {}).get("us-gaap") or {}).get(tag)
    return ((node or {}).get("units") or {}).get("USD") or []


def _best(rows: list[dict], acc: str) -> dict | None:
    """Among duplicates of the same period: the filing's own report wins, else the most recently filed."""
    if not rows:
        return None
    own = [r for r in rows if _norm_acc(r.get("accn")) == acc] if acc else []
    pool = own or rows
    return max(pool, key=lambda r: r.get("filed") or "")


def _pick(facts: dict, tags: list[str], *, acc: str, form: str, instant: bool, end_lo: date, end_hi: date,
          dur: tuple[int, int] | None, largest: bool = False) -> tuple[float, str] | None:
    """(value in USD, tag) for the first tag (or the largest, for revenue) that has a fact ending in [end_lo, end_hi]."""
    found: list[tuple[float, str]] = []
    for tag in tags:
        cands = []
        for r in _usd_rows(facts, tag):
            e = _d(r.get("end"))
            if e is None or not (end_lo <= e <= end_hi) or "val" not in r:
                continue
            if instant:
                if r.get("start"):
                    continue
            else:
                s = _d(r.get("start"))
                if s is None or not (dur[0] <= (e - s).days <= dur[1]):
                    continue
            cands.append(r)
        # several rows can share an end date (restatements); keep one per (start, end)
        groups: dict[tuple, list[dict]] = {}
        for r in cands:
            groups.setdefault((r.get("start"), r.get("end")), []).append(r)
        picks = [_best(g, acc) for g in groups.values()]
        picks = [p for p in picks if p]
        if not picks:
            continue
        top = max(picks, key=lambda r: (r.get("end") or "", r.get("filed") or ""))
        if not largest:
            return float(top["val"]), tag
        found.append((float(top["val"]), tag))
    if not found:
        return None
    return max(found, key=lambda t: t[0])


def _find_own_end(facts: dict, acc: str, period_end: str | None, form: str) -> date | None:
    """The filing's own period-end date: from the stored period_end (YYYY-MM or full date) checked against the filing's facts."""
    ends: dict[date, int] = {}
    pe = (period_end or "")[:10]
    for tag in ("Assets", "Liabilities", "StockholdersEquity", "Revenues", "NetIncomeLoss",
                "RevenueFromContractWithCustomerExcludingAssessedTax"):
        for r in _usd_rows(facts, tag):
            e = _d(r.get("end"))
            if e is None:
                continue
            if acc and _norm_acc(r.get("accn")) == acc:
                ends[e] = ends.get(e, 0) + 1
            elif not acc and pe and (r.get("end") or "").startswith(pe[:7]) and (r.get("form") or "").startswith(form):
                ends[e] = ends.get(e, 0) + 1
    if not ends:
        return None
    if len(pe) == 10 and _d(pe) in ends:
        return _d(pe)
    if len(pe) >= 7:
        same_month = {e: n for e, n in ends.items() if e.isoformat().startswith(pe[:7])}
        if same_month:
            return max(same_month, key=same_month.get)
    return max(ends)       # the latest period the filing reports = its own


def _days(a: date, b: date) -> int:
    return abs((a - b).days)


# ════════════════════════════════════════════════════════════════════
# 4. VERIFICATION AGAINST THE STORED FILING TEXT
# ════════════════════════════════════════════════════════════════════
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers_in(text: str) -> set[int]:
    out: set[int] = set()
    for m in _TOKEN.finditer(text or ""):
        s = m.group(0).replace(",", "")
        try:
            out.add(int(round(float(s))))
        except ValueError:
            pass
    return out


def appears_in_text(value_usd: float, nums: set[int]) -> bool:
    """True when the value is printed in the filing, in units, thousands, millions (or billions with decimals ignored)."""
    v = abs(value_usd)
    for scale in (1e6, 1e3, 1.0):
        x = round(v / scale)
        if x >= 1 and any(c in nums for c in (x, x - 1, x + 1)):
            return True
    return False


# ════════════════════════════════════════════════════════════════════
# 5. BUILDING THE ROWS FOR ONE FILING
# ════════════════════════════════════════════════════════════════════
YEAR = (340, 380)       # 52/53-week years included
QUARTER = (80, 100)     # 13/14-week quarters included


def rows_for(filing: dict, texts: list[str] | None = None, facts: dict | None = None, verify: bool = True) -> list[tuple]:
    try:
        return _rows_for(filing, texts or [], facts, verify)
    except Exception as e:      # never break ingestion
        log.warning("xbrl: skipped %s %s (%s)", filing.get("ticker"), filing.get("form_type"), e)
        return []


def _rows_for(filing: dict, texts: list[str], facts: dict | None, verify: bool) -> list[tuple]:
    form = filing["form_type"]
    if form not in ("10-K", "10-Q"):
        return []
    acc = _norm_acc(filing.get("accession_no"))
    facts = facts or fetch_facts(filing["ticker"], filing.get("accession_no"))
    if not facts or not facts.get("facts"):
        return []
    own_end = _find_own_end(facts, acc, filing.get("period_end"), form)
    if own_end is None:
        return []
    nums = _numbers_in("\n".join(texts)) if (verify and texts) else None

    annual = form == "10-K"
    fy = filing.get("fiscal_year") or own_end.year
    # (period_key, is_prior, end window, duration window) for the flow statements
    if annual:
        flow = []
        for k in range(3):
            c = date.fromordinal(own_end.toordinal() - round(365.25 * k))
            flow.append((f"FY{fy - k}", 0 if k == 0 else 1, c, 20, YEAR))
        stock = [(f"FY{fy - k}", 0 if k == 0 else 1, date.fromordinal(own_end.toordinal() - round(365.25 * k)), 20)
                 for k in range(2)]
    else:
        y, mo = (filing.get("period_end") or own_end.isoformat())[:4], (filing.get("period_end") or own_end.isoformat())[5:7]
        if not (y.isdigit() and mo.isdigit()):
            y, mo = str(own_end.year), f"{own_end.month:02d}"
        flow = [(f"{y}-{mo}", 0, own_end, 6, QUARTER),
                (f"{int(y) - 1}-{mo}", 1, date.fromordinal(own_end.toordinal() - 365), 20, QUARTER)]
        stock = [(f"{y}-{mo}", 0, own_end, 6)]

    rows: list[tuple] = []
    dropped: list[str] = []
    seen: dict[tuple[str, str], float] = {}

    def emit(metric: str, pkey: str, prior: int, usd: float, check: bool = True) -> None:
        if nums is not None and check and not appears_in_text(usd, nums):
            dropped.append(f"{metric} {pkey}")
            return
        seen[(metric, pkey)] = usd / 1e6
        rows.append((filing["id"], filing["ticker"], form, metric, pkey, usd / 1e6, prior))

    def flow_metrics(tagmap: dict[str, list[str]], periods) -> None:
        for metric, tags in tagmap.items():
            for pkey, prior, centre, tol, dur in periods:
                got = _pick(facts, tags, acc=acc, form=form, instant=False, end_lo=_shift(centre, -tol),
                            end_hi=_shift(centre, tol), dur=dur, largest=(metric == "revenue"))
                if got is None and metric == "cost_of_revenue":
                    parts = [_pick(facts, [t], acc=acc, form=form, instant=False, end_lo=_shift(centre, -tol),
                                   end_hi=_shift(centre, tol), dur=dur) for t in ("CostOfGoodsSold", "CostOfServices")]
                    if all(parts):
                        got = (sum(p[0] for p in parts), "parts")
                if got is None:
                    continue
                v = got[0]
                if metric in ("capex", "buybacks"):
                    v = abs(v)
                emit(metric, pkey, prior, v)

    flow_metrics(INCOME_TAGS, flow)
    if annual:                                        # 10-Q cash flow is year-to-date, so it is not comparable
        flow_metrics(CASHFLOW_TAGS, flow)

    for metric, tags in BALANCE_TAGS.items():
        for pkey, prior, centre, tol in stock:
            got = _pick(facts, tags, acc=acc, form=form, instant=True, end_lo=_shift(centre, -tol),
                        end_hi=_shift(centre, tol), dur=None)
            if got is None and metric == "total_liabilities":
                ta = seen.get(("total_assets", pkey))
                eq = _pick(facts, [_EQUITY_WITH_MINORITY, "StockholdersEquity"], acc=acc, form=form, instant=True,
                           end_lo=_shift(centre, -tol), end_hi=_shift(centre, tol), dur=None)
                if ta and eq and 0 < eq[0] / 1e6 < ta:       # identity: assets = liabilities + equity (incl. minorities)
                    emit(metric, pkey, prior, ta * 1e6 - eq[0], check=False)
                continue
            if got is not None:
                emit(metric, pkey, prior, got[0])

    # gross profit derived like the text extractor does (some companies print no gross-profit line)
    for pkey in {k[1] for k in seen}:
        if ("gross_profit", pkey) not in seen and ("revenue", pkey) in seen and ("cost_of_revenue", pkey) in seen:
            rv, cs = seen[("revenue", pkey)], seen[("cost_of_revenue", pkey)]
            if 0 < cs < rv:
                prior = next(r[6] for r in rows if r[4] == pkey)
                rows.append((filing["id"], filing["ticker"], form, "gross_profit", pkey, rv - cs, prior))
    if dropped:
        log.info("xbrl: %s %s dropped (not found in filing text): %s", filing["ticker"], form, ", ".join(dropped))
    return _sane(rows)


def _shift(d: date, days: int) -> date:
    return date.fromordinal(d.toordinal() + days)


def _sane(rows: list[tuple]) -> list[tuple]:
    """Same sanity rules the text extractor uses; offending rows are removed, never altered."""
    by: dict[str, dict[str, float]] = {}
    for r in rows:
        by.setdefault(r[4], {})[r[3]] = r[5]
    bad: set[tuple[str, str]] = set()
    for pkey, m in by.items():
        rev = m.get("revenue")
        if rev is not None and rev <= 0:
            bad.add(("revenue", pkey))
            rev = None
        if rev is not None:
            if m.get("gross_profit") is not None and m["gross_profit"] > rev * 1.0001:
                bad.add(("gross_profit", pkey))
            for k in ("rnd", "sga", "cost_of_revenue"):
                if m.get(k) is not None and abs(m[k]) > rev * 1.0001:
                    bad.add((k, pkey))
        ta = m.get("total_assets")
        if ta is not None and ta > 0:
            for k in ("cash", "short_investments", "inventory", "total_current_assets", "total_liabilities",
                      "total_current_liabilities", "long_term_debt"):
                if m.get(k) is not None and (m[k] < 0 or m[k] > ta * 1.0001):
                    bad.add((k, pkey))
    return [r for r in rows if (r[3], r[4]) not in bad]


# ════════════════════════════════════════════════════════════════════
# 6. HOOKS USED BY analytics.py
# ════════════════════════════════════════════════════════════════════
def sufficient(rows: list[tuple], form: str) -> bool:
    """True when the headline numbers of the filing's OWN period are all present (then no text extraction is needed)."""
    own = {r[3] for r in rows if r[6] == 0}
    return all(m in own for m in CORE.get(form, ()))


def merge(text_rows: list[tuple], xbrl_rows: list[tuple]) -> list[tuple]:
    """XBRL rows win over text-extracted rows for the same metric + period; text rows only fill what XBRL lacks."""
    if not xbrl_rows:
        return text_rows
    have = {(r[3], r[4]) for r in xbrl_rows}
    return [r for r in text_rows if (r[3], r[4]) not in have] + xbrl_rows


if __name__ == "__main__":       # python -X utf8 xbrl_metrics.py NVDA WMT XOM JNJ ...   (coverage report per company)
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from dotenv import load_dotenv
    load_dotenv()
    import analytics
    import model
    logging.basicConfig(level=logging.INFO)
    want = [a.upper() for a in sys.argv[1:]]
    keys = list(INCOME_TAGS) + list(BALANCE_TAGS) + ["operating_cash_flow", "capex"]
    for f in model.list_filings():
        if f["form_type"] not in ("10-K", "10-Q") or (want and f["ticker"] not in want):
            continue
        texts = analytics._filing_text_candidates(f)
        x = rows_for(f, texts)
        own = {r[3] for r in x if r[6] == 0}
        miss = [k for k in keys if k not in own and not (f["form_type"] == "10-Q" and k in CASHFLOW_TAGS)]
        print(f"{f['ticker']:6} {f['form_type']:5} {str(f['period_end'])[:10]:10} xbrl rows={len(x):3}  "
              f"sufficient={sufficient(x, f['form_type'])}  missing={', '.join(miss) or '-'}")
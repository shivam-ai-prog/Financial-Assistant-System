"""Analytical frameworks computed from the stored, verified XBRL facts: DuPont, ROIC vs cost of capital, Altman Z-score, Beneish M-score
and cash-flow quality. The code finds and calculates every number (standard published formulas, the authors' own cut-offs, nothing
tuned); the AI only explains the results afterwards (report.py) and every figure it writes is checked against these tables.

  blocks(tickers)  -> (report blocks, markdown of the same tables for the AI)
  compute(t, data, sic, dbt)  -> {framework: {period: {...}}}   (pure function, unit-tested)

Notes that matter when reading the output:
- Annual (10-K) data only. A year appears only when the company reports every input of that framework; otherwise the framework says
  which input is missing. Nothing is estimated.
- Altman Z uses the public float (EntityPublicFloat, measured at mid-year) in place of market value of equity - a proxy.
- Altman and Beneish were built for non-financial companies: they are not computed for banks, insurers and similar (SEC division H).
- ROIC is compared with the company's own after-tax cost of debt from the filings. A cost of CAPITAL (WACC) needs a market cost of
  equity, which no filing contains, so a WACC is used only when you supply one (env WACC_PERCENT) and is labelled as your assumption.
"""
from __future__ import annotations

import math
import os

import metrics as M

TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "ebit": ["OperatingIncomeLoss"],
    "interest": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet", "Depreciation"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity"],
    "equity_total": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "ca": ["AssetsCurrent"],
    "cl": ["LiabilitiesCurrent"],
    "liabilities": ["Liabilities"],
    "retained": ["RetainedEarningsAccumulatedDeficit"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent", "AccountsAndOtherReceivablesNetCurrent"],
    "ppe": ["PropertyPlantAndEquipmentNet"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "cogs": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"],
    "gross": ["GrossProfit"],
    "ltd": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "float": ["EntityPublicFloat"],
}
LABEL = {"revenue": "revenue", "net_income": "net income", "pretax": "pre-tax income", "tax": "income tax", "ebit": "operating income",
         "interest": "interest expense", "cfo": "operating cash flow", "capex": "capital expenditure", "da": "depreciation and amortisation",
         "assets": "total assets", "equity": "shareholders' equity", "ca": "current assets", "cl": "current liabilities",
         "liabilities": "total liabilities", "retained": "retained earnings", "receivables": "receivables", "ppe": "property, plant and equipment",
         "sga": "SG&A", "gross": "gross profit", "ltd": "long-term debt", "float": "public float"}

ALTMAN = {"Z": ((1.2, 1.4, 3.3, 0.6, 1.0), 1.81, 2.99), "Z2": ((6.56, 3.26, 6.72, 1.05), 1.1, 2.6)}      # (weights, distress below, safe above)
BENEISH_CUT = -1.78


def _val(d: dict, key: str):
    for tag in TAGS.get(key, []):
        if tag in d:
            return d[tag][0]
    return None


def inputs(d: dict) -> dict:
    """{key: value | None} for one period of facts {concept: (value, unit, flow)}."""
    x = {k: _val(d, k) for k in TAGS}
    if x["gross"] is None and x["revenue"] is not None and x["cogs"] is not None:
        x["gross"] = x["revenue"] - x["cogs"]
    if x["equity_total"] is None:
        x["equity_total"] = x["equity"]
    if x["liabilities"] is None and x["assets"] is not None and x["equity_total"] is not None:
        x["liabilities"] = x["assets"] - x["equity_total"]
    return x


def _need(x: dict, keys: list[str]) -> list[str]:
    return [LABEL.get(k, k) for k in keys if x.get(k) is None]


def _div(a, b):
    return None if a is None or b in (None, 0) else a / b


def _ln(v):
    return math.log(v) if v is not None and v > 0 else None


def _avg(a, b):
    return None if a is None or b is None else (a + b) / 2.0


# ----------------------------------------------------------------------------------------------------------------- DuPont
def dupont(xs: dict, periods: list[str]) -> dict:
    out: dict = {}
    for i, p in enumerate(periods[1:], 1):
        a, b = xs[p], xs[periods[i - 1]]
        miss = _need(a, ["net_income", "revenue", "assets", "equity"]) + _need(b, ["assets", "equity"])
        if miss:
            out[p] = {"missing": sorted(set(miss))}
            continue
        aa, ee = _avg(a["assets"], b["assets"]), _avg(a["equity"], b["equity"])
        r = {"roe": _div(a["net_income"], ee), "net_margin": _div(a["net_income"], a["revenue"]),
             "asset_turnover": _div(a["revenue"], aa), "equity_multiplier": _div(aa, ee)}
        five = a["pretax"] is not None and a["ebit"] is not None and a["pretax"] > 0 and a["ebit"] > 0 and a["net_income"] > 0
        if five:
            r.update(tax_burden=a["net_income"] / a["pretax"], interest_burden=a["pretax"] / a["ebit"], ebit_margin=a["ebit"] / a["revenue"])
        out[p] = r
    ps = [p for p in periods[1:] if "roe" in out.get(p, {})]
    for i in range(1, len(ps)):
        cur, old = out[ps[i]], out[ps[i - 1]]
        keys = ["tax_burden", "interest_burden", "ebit_margin", "asset_turnover", "equity_multiplier"] if "ebit_margin" in cur and "ebit_margin" in old \
            else ["net_margin", "asset_turnover", "equity_multiplier"]
        logs = {k: (_ln(cur[k]), _ln(old[k])) for k in keys}
        d_roe = cur["roe"] - old["roe"]
        if cur["roe"] > 0 and old["roe"] > 0 and all(None not in v for v in logs.values()) and abs(d_roe) > 1e-9:
            tot = math.log(cur["roe"]) - math.log(old["roe"])
            cur["attrib"] = {k: d_roe * (v[0] - v[1]) / tot * 100.0 for k, v in logs.items()}        # points of ROE, sums to the change
            cur["d_roe"] = d_roe * 100.0
    return out


# ------------------------------------------------------------------------------------------------------------------ Altman
def altman(xs: dict, periods: list[str], sic_div: str) -> dict:
    if sic_div == "H":
        return {"na": "not meaningful for banks, insurers and other financial companies (balance sheets work differently)"}
    out: dict = {}
    for p in periods:
        x = xs[p]
        miss = _need(x, ["ca", "cl", "retained", "ebit", "assets", "liabilities", "revenue"])
        if miss:
            out[p] = {"missing": miss}
            continue
        ta = x["assets"]
        x1, x2, x3 = (x["ca"] - x["cl"]) / ta, x["retained"] / ta, x["ebit"] / ta
        x5 = x["revenue"] / ta
        manufacturer = sic_div == "D" and x["float"] not in (None, 0)
        if manufacturer:
            x4 = x["float"] / x["liabilities"] if x["liabilities"] else None
            w, lo, hi = ALTMAN["Z"]
            z = None if x4 is None else w[0] * x1 + w[1] * x2 + w[2] * x3 + w[3] * x4 + w[4] * x5
            model_name = "Z-score (public manufacturer; public float stands in for market value)"
        else:
            eq = x["equity_total"]
            x4 = eq / x["liabilities"] if eq is not None and x["liabilities"] else None
            w, lo, hi = ALTMAN["Z2"]
            z = None if x4 is None else w[0] * x1 + w[1] * x2 + w[2] * x3 + w[3] * x4
            model_name = "Z''-score (non-manufacturer, book equity)"
        if z is None:
            out[p] = {"missing": ["total liabilities"]}
            continue
        out[p] = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5 if manufacturer else None, "z": z, "model": model_name,
                  "zone": "safe zone" if z > hi else ("grey zone" if z >= lo else "distress zone"), "lo": lo, "hi": hi}
    return out


# ----------------------------------------------------------------------------------------------------------------- Beneish
def beneish(xs: dict, periods: list[str], sic_div: str) -> dict:
    if sic_div == "H":
        return {"na": "not meaningful for banks, insurers and other financial companies"}
    out: dict = {}
    need = ["receivables", "revenue", "gross", "ca", "ppe", "assets", "da", "sga", "net_income", "cfo", "cl", "ltd"]
    for i, p in enumerate(periods[1:], 1):
        a, b = xs[p], xs[periods[i - 1]]
        miss = sorted(set(_need(a, need) + _need(b, need[:-3] + ["cl", "ltd"])))
        if miss:
            out[p] = {"missing": miss}
            continue
        try:
            dsri = (a["receivables"] / a["revenue"]) / (b["receivables"] / b["revenue"])
            gmi = (b["gross"] / b["revenue"]) / (a["gross"] / a["revenue"])
            aqi = (1 - (a["ca"] + a["ppe"]) / a["assets"]) / (1 - (b["ca"] + b["ppe"]) / b["assets"])
            sgi = a["revenue"] / b["revenue"]
            depi = (b["da"] / (b["da"] + b["ppe"])) / (a["da"] / (a["da"] + a["ppe"]))
            sgai = (a["sga"] / a["revenue"]) / (b["sga"] / b["revenue"])
            lvgi = ((a["cl"] + a["ltd"]) / a["assets"]) / ((b["cl"] + b["ltd"]) / b["assets"])
            tata = (a["net_income"] - a["cfo"]) / a["assets"]
        except ZeroDivisionError:
            out[p] = {"missing": ["a zero denominator"]}
            continue
        m = (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)
        out[p] = {"dsri": dsri, "gmi": gmi, "aqi": aqi, "sgi": sgi, "depi": depi, "sgai": sgai, "lvgi": lvgi, "tata": tata, "m": m,
                  "flag": "above the -1.78 cut-off (manipulation indicator)" if m > BENEISH_CUT else "below the -1.78 cut-off (no indicator)"}
    return out


# ---------------------------------------------------------------------------------------------------------- cash-flow quality
def cashflow_quality(xs: dict, periods: list[str]) -> dict:
    out: dict = {}
    for i, p in enumerate(periods):
        x = xs[p]
        miss = _need(x, ["net_income", "cfo"])
        if miss:
            out[p] = {"missing": miss}
            continue
        prev = xs[periods[i - 1]] if i else None
        r = {"cfo": x["cfo"], "net_income": x["net_income"], "cfo_to_ni": _div(x["cfo"], x["net_income"]) if x["net_income"] > 0 else None}
        if x["capex"] is not None:
            r["fcf"] = x["cfo"] - x["capex"]
            r["fcf_to_ni"] = _div(r["fcf"], x["net_income"]) if x["net_income"] > 0 else None
            r["capex_to_da"] = _div(x["capex"], x["da"]) if x["da"] else None
        aa = _avg(x["assets"], prev["assets"]) if prev and prev["assets"] is not None else x["assets"]
        r["accruals"] = _div(x["net_income"] - x["cfo"], aa)
        out[p] = r
    ok = [p for p in periods[-3:] if "cfo" in out.get(p, {})]
    if len(ok) == 3:
        ni, cf = sum(out[p]["net_income"] for p in ok), sum(out[p]["cfo"] for p in ok)
        if ni > 0:
            out[ok[-1]]["cum3"] = cf / ni
    return out


# --------------------------------------------------------------------------------------------------------------------- ROIC
def roic(xs: dict, periods: list[str], dbt: dict) -> dict:
    """dbt: {period: (total debt, total cash)} from the metrics engine (the AI-planned, audited definitions)."""
    out: dict = {}
    for i, p in enumerate(periods[1:], 1):
        a, b, q = xs[p], xs[periods[i - 1]], periods[i - 1]
        miss = _need(a, ["ebit", "tax", "pretax", "equity_total"]) + _need(b, ["equity_total"])
        if miss or p not in dbt or q not in dbt or None in dbt[p] or None in dbt[q]:
            out[p] = {"missing": sorted(set(miss)) or ["total debt / cash (not in this company's metric plan)"]}
            continue
        if a["pretax"] <= 0:
            out[p] = {"missing": ["a positive pre-tax income (tax rate is not meaningful)"]}
            continue
        rate = min(max(a["tax"] / a["pretax"], 0.0), 0.5)
        nopat = a["ebit"] * (1 - rate)
        ic = lambda x_, d_: x_["equity_total"] + d_[0] - d_[1]
        ic_a, ic_b = ic(a, dbt[p]), ic(b, dbt[q])
        avg_ic = (ic_a + ic_b) / 2.0
        if avg_ic <= 0:
            out[p] = {"missing": ["a positive invested capital"]}
            continue
        r = {"tax_rate": rate, "nopat": nopat, "invested_capital": avg_ic, "roic": nopat / avg_ic}
        avg_debt = (dbt[p][0] + dbt[q][0]) / 2.0
        if a["interest"] is not None and avg_debt > 0:
            r["cost_of_debt"] = a["interest"] / avg_debt * (1 - rate)
            r["spread_vs_debt"] = r["roic"] - r["cost_of_debt"]
        out[p] = r
    return out


def compute(t: str, data: dict, sic_div: str, dbt: dict | None = None) -> dict:
    """data: {(ticker, period): {concept: (value, unit, flow)}} (metrics._load('10-K', [t]))."""
    periods = sorted((p for (tk, p) in data if tk == t and p.startswith("FY")), key=M._sort_key)
    xs = {p: inputs(data[(t, p)]) for p in periods}
    if len(periods) < 1:
        return {}
    return {"dupont": dupont(xs, periods), "roic": roic(xs, periods, dbt or {}), "altman": altman(xs, periods, sic_div),
            "beneish": beneish(xs, periods, sic_div), "cashflow": cashflow_quality(xs, periods), "periods": periods}


# ------------------------------------------------------------------------------------------------------------------ reading
def _p(v, d=1):
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def _x(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}x"


def _n(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}"


def _usd(v):
    return "n/a" if v is None else M.fmt(v, "money")


_FACTOR = {"net_margin": "net margin", "asset_turnover": "asset turnover", "equity_multiplier": "financial leverage",
           "tax_burden": "tax burden", "interest_burden": "interest burden", "ebit_margin": "operating margin"}


def readings(res: dict) -> list[str]:
    """Plain sentences from the computed numbers (the AI may reword them, never change a number)."""
    out = []
    dp = res.get("dupont") or {}
    last = next((p for p in reversed(res.get("periods", [])) if "attrib" in dp.get(p, {})), None)
    if last:
        r = dp[last]
        top = sorted(r["attrib"].items(), key=lambda kv: -abs(kv[1]))
        parts = ", ".join(f"{_FACTOR[k]} {v:+.1f} points" for k, v in top[:3])
        out.append(f"DuPont: return on equity {'rose' if r['d_roe'] > 0 else 'fell'} {abs(r['d_roe']):.1f} points to {_p(r['roe'])} in {last}; "
                   f"the change splits into {parts}.")
    elif dp:
        p = next((p for p in reversed(res.get("periods", [])) if "roe" in dp.get(p, {})), None)
        if p:
            r = dp[p]
            out.append(f"DuPont: return on equity {_p(r['roe'])} in {p} = net margin {_p(r['net_margin'])} x asset turnover "
                       f"{_x(r['asset_turnover'])} x equity multiplier {_x(r['equity_multiplier'])}.")
    ro = res.get("roic") or {}
    p = next((p for p in reversed(res.get("periods", [])) if "roic" in ro.get(p, {})), None)
    if p:
        r = ro[p]
        s = f"ROIC: {_p(r['roic'])} in {p}"
        if "cost_of_debt" in r:
            s += f" against an after-tax cost of debt of {_p(r['cost_of_debt'])}, a spread of {r['spread_vs_debt'] * 100:+.1f} points"
        w = os.getenv("WACC_PERCENT", "").strip()
        if w:
            try:
                wv = float(w) / 100.0
                s += f"; against your assumed WACC of {w}% the spread is {(r['roic'] - wv) * 100:+.1f} points ({'creating' if r['roic'] > wv else 'not covering'} its cost of capital)"
            except ValueError:
                pass
        out.append(s + ".")
    al = res.get("altman") or {}
    p = next((p for p in reversed(res.get("periods", [])) if "z" in al.get(p, {})), None)
    if p:
        r = al[p]
        out.append(f"Altman: {r['model'].split(' (')[0]} {r['z']:.2f} in {p} - {r['zone']} (distress below {r['lo']}, safe above {r['hi']}).")
    bn = res.get("beneish") or {}
    p = next((p for p in reversed(res.get("periods", [])) if "m" in bn.get(p, {})), None)
    if p:
        out.append(f"Beneish: M-score {bn[p]['m']:.2f} in {p}, {bn[p]['flag']}.")
    cq = res.get("cashflow") or {}
    p = next((p for p in reversed(res.get("periods", [])) if "cfo" in cq.get(p, {})), None)
    if p:
        r = cq[p]
        s = f"Cash-flow quality: operating cash flow was {_usd(r['cfo'])} against net income of {_usd(r['net_income'])}"
        if r.get("cfo_to_ni") is not None:
            c = r["cfo_to_ni"]
            s += f" ({_x(c)}; {'earnings are fully backed by cash' if c >= 1 else ('mostly backed by cash' if c >= 0.7 else 'weakly backed by cash')})"
        if r.get("accruals") is not None:
            s += f"; accruals ratio {_p(r['accruals'])} of assets"
        out.append(s + ".")
    return out


# ---------------------------------------------------------------------------------------------------------------- report blocks
def _row(label, periods, get):
    return [label] + [get(p) for p in periods]


def tables(name: str, res: dict) -> list:
    """Report blocks for one company."""
    blocks: list = []
    pers = res.get("periods", [])

    def show(title, d, rows, note=None):
        ok = [p for p in pers if p in d and "missing" not in d[p]]
        if not ok:
            miss = sorted({m for p in pers if p in d for m in d[p].get("missing", [])})
            blocks.append(("p", f"**{title}**"))
            why = d["na"] if "na" in d else (("missing " + ", ".join(miss)) if miss else "not enough years of data")
            blocks.append(("note", f"Not computed: {why}."))
            return
        blocks.append(("p", f"**{title}**"))
        blocks.append(("table", ["Item"] + ok, [r for r in (_row(lbl, ok, f) for lbl, f in rows) if any(c != "n/a" for c in r[1:])]))
        if note:
            blocks.append(("note", note))

    dp = res.get("dupont") or {}
    rows = [("Return on equity", lambda p: _p(dp[p].get("roe"))), ("Net margin", lambda p: _p(dp[p].get("net_margin"))),
            ("Asset turnover", lambda p: _x(dp[p].get("asset_turnover"))), ("Equity multiplier", lambda p: _x(dp[p].get("equity_multiplier")))]
    if any("ebit_margin" in v for v in dp.values()):
        rows = rows[:1] + [("Tax burden (net income / pre-tax income)", lambda p: _p(dp[p].get("tax_burden"))),
                           ("Interest burden (pre-tax / operating income)", lambda p: _p(dp[p].get("interest_burden"))),
                           ("Operating margin", lambda p: _p(dp[p].get("ebit_margin")))] + rows[2:]
    for k, lbl in _FACTOR.items():
        if any(k in v.get("attrib", {}) for v in dp.values()):
            rows.append((f"Contribution to the change in ROE: {lbl} (points)", lambda p, k=k: (f"{dp[p]['attrib'][k]:+.1f}" if "attrib" in dp[p] and k in dp[p]["attrib"] else "n/a")))
    show(f"{name} - DuPont analysis (why return on equity moves)", dp, rows,
         "ROE = net margin x asset turnover x equity multiplier, using average balances. The contributions are an exact split of the "
         "year's change in ROE in percentage points.")
    ro = res.get("roic") or {}
    show(f"{name} - ROIC and the cost of debt", ro,
         [("NOPAT (operating income after tax)", lambda p: _usd(ro[p].get("nopat"))), ("Average invested capital", lambda p: _usd(ro[p].get("invested_capital"))),
          ("ROIC", lambda p: _p(ro[p].get("roic"))), ("After-tax cost of debt", lambda p: _p(ro[p].get("cost_of_debt"))),
          ("ROIC minus cost of debt (points)", lambda p: "n/a" if ro[p].get("spread_vs_debt") is None else f"{ro[p]['spread_vs_debt'] * 100:+.1f}")],
         "Invested capital = equity + debt - cash. A cost of capital (WACC) needs a market cost of equity that no filing contains, so it is "
         "only shown when you set WACC_PERCENT yourself.")
    al = res.get("altman") or {}
    show(f"{name} - Altman Z-score (financial distress)", al,
         [("Working capital / assets", lambda p: _n(al[p].get("x1"))), ("Retained earnings / assets", lambda p: _n(al[p].get("x2"))),
          ("Operating income / assets", lambda p: _n(al[p].get("x3"))), ("Equity / liabilities", lambda p: _n(al[p].get("x4"))),
          ("Sales / assets (Z only)", lambda p: _n(al[p].get("x5"))), ("Z-score", lambda p: _n(al[p].get("z"))),
          ("Zone", lambda p: al[p].get("zone", "n/a")), ("Model", lambda p: al[p].get("model", "n/a").split(" (")[0])],
         "Published cut-offs: Z'' distress below 1.1, safe above 2.6; Z distress below 1.81, safe above 2.99. A screening signal, not a forecast.")
    bn = res.get("beneish") or {}
    show(f"{name} - Beneish M-score (earnings-manipulation indicators)", bn,
         [(lbl, lambda p, k=k: _n(bn[p].get(k))) for k, lbl in (("dsri", "Days' sales in receivables index"), ("gmi", "Gross margin index"),
                                                                ("aqi", "Asset quality index"), ("sgi", "Sales growth index"),
                                                                ("depi", "Depreciation index"), ("sgai", "SG&A index"),
                                                                ("lvgi", "Leverage index"), ("tata", "Total accruals / assets"), ("m", "M-score"))] +
         [("Reading", lambda p: "above -1.78" if bn[p].get("m", -9) > BENEISH_CUT else "below -1.78")],
         "Above -1.78 is the authors' cut-off for a possible manipulator; fast-growing or acquisitive companies often score above it for honest "
         "reasons, so treat it as a question to investigate, not a finding.")
    cq = res.get("cashflow") or {}
    show(f"{name} - Cash-flow quality", cq,
         [("Operating cash flow", lambda p: _usd(cq[p].get("cfo"))), ("Net income", lambda p: _usd(cq[p].get("net_income"))),
          ("Operating cash flow / net income", lambda p: _x(cq[p].get("cfo_to_ni"))), ("Free cash flow", lambda p: _usd(cq[p].get("fcf"))),
          ("Free cash flow / net income", lambda p: _x(cq[p].get("fcf_to_ni"))), ("Capex / depreciation", lambda p: _x(cq[p].get("capex_to_da"))),
          ("Accruals / average assets", lambda p: _p(cq[p].get("accruals"))), ("3-year operating cash flow / net income", lambda p: _x(cq[p].get("cum3")))],
         "Above 1.0x means reported profit is backed by cash; a persistently positive accruals ratio means profit is outrunning cash.")
    return blocks


def blocks(tickers: list[str]) -> tuple[list, str]:
    """(report blocks, markdown for the AI) for every company that has stored annual facts. Never raises: a failure gives a note."""
    out: list = []
    md: list[str] = []
    for t in tickers:
        try:
            data = M._load("10-K", [t])
            sic = M.industry(t)["sic"]
            div = M._division(sic) if sic else ""
            dbt: dict = {}
            try:
                df = M.table("10-K", [t])
                if not df.empty and "total_debt" in df.columns and "total_cash" in df.columns:
                    for r in df[df["ticker"] == t].itertuples():
                        dbt[r.period] = (None if r.total_debt != r.total_debt else r.total_debt, None if r.total_cash != r.total_cash else r.total_cash)
            except Exception:
                pass
            res = compute(t, data, div, dbt)
            if not res:
                continue
            nm = _name(t)
            b = tables(nm, res)
            rd = readings(res)
            out += [("h3", f"Analytical frameworks - {nm}")] + b
            md.append(f"## {nm}\n" + "\n".join(rd))
            res["readings"] = rd
        except Exception as e:                                           # a failure here never stops the report
            out.append(("note", f"Analytical frameworks could not be computed for {t}: {e}"))
    return out, "\n\n".join(md)


def _name(t: str) -> str:
    try:
        import charts
        return charts.name(t)
    except Exception:
        return t
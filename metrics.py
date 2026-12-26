"""metrics.py - AI-planned financial metrics, scorecard and peer comparison for ANY company, computed from XBRL facts (facts.py).

How it works
  * The AI decides WHICH metrics matter for the companies being analysed. It sees the XBRL concepts each company reports
    (with their latest values) and writes every metric as a formula, e.g. "NetIncomeLoss / StockholdersEquity".
  * Code checks every formula (known concepts, consistent units: money, shares, per-share, ratios) and computes it from the
    stored, filing-verified facts. A value that cannot be computed is n/a; the AI never produces or changes a number.
  * A second AI pass reviews coverage: it sees which planned metrics could not be computed and what important metrics may
    still be missing, then returns the final list. The plan is stored per company group, so reports are reproducible and
    auditable (see definitions()).
  * No sector rules and no metric list in code. Ratings come from peer rank (3+ companies) or the company's own trend.

Basis: "10-K" (annual, periods like FY2025) or "10-Q" (quarterly, periods like 2026-07). Money is US$ millions.
"""
from __future__ import annotations

import ast
import json
import logging
import math
import re
import statistics
import time

import pandas as pd

import facts
import model

log = logging.getLogger("metrics")

# ════════════════════════════════════════════════════════════════════
# 1. UNITS AND THE FORMULA LANGUAGE
# ════════════════════════════════════════════════════════════════════
RATIO_KINDS = ("pct", "x", "days")
KIND_NAMES = ("money", "pct", "x", "eps", "count", "days")          # how a value is shown: US$ millions | percent | multiple | US$ per share | millions of shares
_UNIT = {"USD": {"USD": 1}, "USD/shares": {"USD": 1, "shares": -1}, "shares": {"shares": 1}, "pure": {}}
_KIND_UNIT = {"money": {"USD": 1}, "pct": {}, "x": {}, "eps": {"USD": 1, "shares": -1}, "count": {"shares": 1}, "days": {}}
_FUNCS = {"coalesce", "abs", "max", "min"}
MAX_ITEMS = 60


class FormulaError(ValueError):
    pass


def _u_mul(a: dict, b: dict, sign: int = 1) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + sign * v
    return {k: v for k, v in out.items() if v}


def _parse(expr: str):
    try:
        return ast.parse(str(expr).strip(), mode="eval").body
    except SyntaxError as e:
        raise FormulaError(f"syntax error: {e.msg}") from None


class _RenamePrev(ast.NodeTransformer):
    def visit_Call(self, node):                           # keep the function name (coalesce), rename only its arguments
        node.args = [self.visit(a) for a in node.args]
        return node

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id="prev_" + node.id, ctx=ast.Load()), node)


class _ExpandAvg(ast.NodeTransformer):
    """avg(Concept) -> (Concept + prev_Concept) / 2: the average of the balance at the start and the end of the period."""
    def __init__(self, concepts: set[str]):
        self.concepts = concepts                       # raw concepts and the keys of earlier items

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "avg":
            if len(node.args) != 1 or node.keywords:
                raise FormulaError("avg() takes one argument")
            arg = node.args[0]
            funcs = {n.func.id for n in ast.walk(arg) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            names = {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)} - funcs
            bad = sorted(names - self.concepts)
            if bad:
                raise FormulaError("avg() cannot use: " + ", ".join(bad[:4]) + " (not a balance-sheet concept of these companies or the key of an earlier item)")
            if not names or funcs - {"coalesce"}:
                raise FormulaError("avg() takes a balance-sheet concept or the key of an earlier balance-sheet item")
            prev = _RenamePrev().visit(ast.parse(ast.unparse(arg), mode="eval").body)
            return ast.copy_location(ast.BinOp(left=ast.BinOp(left=self.generic_visit(arg), op=ast.Add(), right=prev),
                                               op=ast.Div(), right=ast.Constant(2)), node)
        return self.generic_visit(node)


def _names(node) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
    return out


_REAL = [0]                       # how many real (non-literal) values the formula being evaluated used
_ZERO_FILL: set[str] = set()      # concepts whose value was replaced by a literal 0 in the formula being evaluated


def _known(data: dict, t: str, period: str | None = None) -> set[str]:
    """Concepts the company reports: with a period, only those in the periods right before and after it (a tag present next door but
    missing here is a data gap; a tag absent for several periods was simply discontinued and means 0)."""
    if period is None:
        return {c for (tk, _p), d in data.items() if tk == t for c in d}
    ps = sorted((p for (tk, p) in data if tk == t), key=_sort_key)
    if period not in ps:
        return set()
    i = ps.index(period)
    return {c for j in (i - 1, i + 1) if 0 <= j < len(ps) for c in data[(t, ps[j])]}


def _ev(node, env: dict):
    """-> (value | None, unit dict | None, time exponent | None). Time exponent: 1 = a flow over the period (revenue, profit),
    0 = a balance (assets) or a ratio of two flows. Flow / balance has exponent 1, so code annualises it on a quarterly basis.
    Raises FormulaError for anything not allowed."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if node.value == 0:
            return 0.0, None, None                        # a literal zero fits any unit (coalesce(PreferredStockValue, 0))
        return float(node.value), {}, 0
    if isinstance(node, ast.Name):
        r = env.get(node.id, (None, None, None))
        if r[0] is not None:
            _REAL[0] += 1                                 # a real reported value contributed to this formula
        return r
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v, u, t = _ev(node.operand, env)
        return (None if v is None else (-v if isinstance(node.op, ast.USub) else v)), u, t
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        (a, ua, ta), (b, ub, tb) = _ev(node.left, env), _ev(node.right, env)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if ua is not None and ub is not None and ua != ub:
                raise FormulaError("cannot add or subtract values with different units")
            if ta is not None and tb is not None and ta != tb:
                raise FormulaError("cannot add or subtract a period flow (revenue, profit) and a balance (assets, equity)")
            u, t = (ua if ua is not None else ub), (ta if ta is not None else tb)
            if a is None or b is None:
                return None, u, t
            return (a + b if isinstance(node.op, ast.Add) else a - b), u, t
        sign = 1 if isinstance(node.op, ast.Mult) else -1
        u = None if ua is None or ub is None else _u_mul(ua, ub, sign)
        t = None if ta is None or tb is None else ta + sign * tb
        if a is None or b is None:
            return None, u, t
        if isinstance(node.op, ast.Mult):
            return a * b, u, t
        return (None if b <= 0 else a / b), u, t
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        res = [_ev(x, env) for x in node.args]
        if not res:
            raise FormulaError(f"{node.func.id}() needs arguments")
        units = [u for _, u, _ in res if u is not None]
        times = [t for _, _, t in res if t is not None]
        if any(u != units[0] for u in units):
            raise FormulaError(f"{node.func.id}() arguments have different units")
        if any(t != times[0] for t in times):
            raise FormulaError(f"{node.func.id}() arguments mix period flows and balances")
        unit, tm = (units[0] if units else None), (times[0] if times else None)
        vals = [v for v, _, _ in res if v is not None]
        name = node.func.id
        if name == "abs":
            return (abs(res[0][0]) if res[0][0] is not None else None), unit, tm
        if not vals:
            return None, unit, tm
        if name == "coalesce" and len(res) > 1:                     # the literal-0 fallback was used: remember which real alternatives were empty
            first = next(i for i, (v, _, _) in enumerate(res) if v is not None)
            a = node.args[first]
            if isinstance(a, ast.Constant) and a.value == 0:
                for earlier in node.args[:first]:
                    _ZERO_FILL.update(_names(earlier))
        return (vals[0] if name == "coalesce" else max(vals) if name == "max" else min(vals)), unit, tm
    raise FormulaError("only + - * /, parentheses, numbers, concept names and coalesce/abs/max/min are allowed")


# ════════════════════════════════════════════════════════════════════
# 2. THE PLAN: validation of what the AI proposed
# ════════════════════════════════════════════════════════════════════
CANONICAL = ("revenue", "net_income", "operating_income", "gross_profit", "operating_cash_flow", "total_assets", "total_equity")


def _clean(raw, seen: set[str]) -> dict:
    """One plan item from the AI, normalised. Raises FormulaError when it is unusable."""
    if not isinstance(raw, dict):
        raise FormulaError("not an object")
    key = str(raw.get("key", "")).strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", key):
        raise FormulaError(f"bad key {key!r}")
    if key in seen:
        raise FormulaError("duplicate key")
    kind = str(raw.get("kind", "")).strip().lower()
    if kind not in KIND_NAMES:
        raise FormulaError(f"kind must be one of {KIND_NAMES}")
    expr = str(raw.get("expr", "")).strip()
    if not expr or len(expr) > 400:
        raise FormulaError("empty or too long formula")
    try:
        direction = int(raw.get("direction", 0))
    except (TypeError, ValueError):
        direction = 0
    flag = lambda k: raw.get(k) in (True, "true", "True", 1)  # noqa: E731
    label = str(raw.get("label") or key.replace("_", " ").capitalize()).strip()[:80]
    if re.search(r"\b(proxy|approx\w*|estimat\w*|roughly|similar to)\b", label, re.I):
        raise FormulaError("a label must name exactly what the formula measures (no proxies or approximations of another measure)")
    direction = direction if direction in (-1, 0, 1) else 0
    if kind in ("money", "count", "eps"):
        direction = 0                                        # sizes and per-share levels are never rated or ranked; only ratios are
    try:
        gdir = int(raw.get("growth_direction", 0))
    except (TypeError, ValueError):
        gdir = 0
    try:
        tier = int(raw.get("tier"))
    except (TypeError, ValueError):
        tier = 0
    if tier not in (1, 2, 3):
        tier = 1 if flag("headline") else 2
    if flag("headline"):
        tier = 1
    return {"key": key, "label": label, "expr": expr, "kind": kind, "direction": direction, "tier": tier, "chart": flag("chart"), "valuation": flag("valuation"),
            "area": (str(raw.get("area") or "Other").strip() or "Other")[:30],
            "growth": flag("growth") and kind in ("money", "eps", "count"), "growth_direction": gdir if gdir in (-1, 0, 1) else 0,
            "headline": flag("headline"), "summary": flag("summary"),
            "skip": [str(x).upper() for x in (raw.get("skip") or []) if isinstance(x, str)][:10]}   # companies whose value is shown as n/a


def _prune(node, known: set[str]):
    """The formula with every unknown concept removed from coalesce/max/min alternatives (an AI may list a tag this company
    does not report). Returns None when nothing usable is left; an unknown concept anywhere else makes the whole formula unusable."""
    if isinstance(node, ast.Name):
        return node if node.id in known else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("coalesce", "max", "min"):
        args = [a for a in (_prune(x, known) for x in node.args) if a is not None]
        return ast.Call(func=node.func, args=args, keywords=[]) if args else None
    if isinstance(node, ast.BinOp):
        l, r = _prune(node.left, known), _prune(node.right, known)
        return None if l is None or r is None else ast.BinOp(left=l, op=node.op, right=r)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub) and not isinstance(node.operand, ast.Constant):
            return None                                      # XBRL values are already signed as reported: a formula must never flip a sign
        o = _prune(node.operand, known)
        return None if o is None else ast.UnaryOp(op=node.op, operand=o)
    if isinstance(node, ast.Call):
        args = [_prune(x, known) for x in node.args]
        return None if any(a is None for a in args) else node
    return node


def _nx(text: str) -> str:
    return re.sub(r"\s+", "", text)


class _Reuse(ast.NodeTransformer):
    """Inside a formula, a part that is exactly the formula of an earlier plan line becomes that line's key, so a derived metric
    (free cash flow, net cash, a margin) can never use other tags than the lines it is built from."""

    def __init__(self, defs: dict[str, str], me: str, root):
        self.defs, self.me, self.root, self.hit = defs, me, root, False

    def _swap(self, node):
        k = self.defs.get(_nx(ast.unparse(node)))
        if k and k != self.me:
            self.hit = True
            return ast.copy_location(ast.Name(id=k, ctx=ast.Load()), node)
        return None

    def visit(self, node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "avg":
            return node                                              # avg() needs the concept itself (it looks at the previous period)
        if node is not self.root and isinstance(node, (ast.BinOp, ast.Call)):
            new = self._swap(node)
            if new is not None:
                return new
        if isinstance(node, ast.BinOp):                              # a bare tag directly beside an operator
            for side in ("left", "right"):
                child = getattr(node, side)
                if isinstance(child, ast.Name):
                    new = self._swap(child)
                    if new is not None:
                        setattr(node, side, new)
        return super().visit(node) if node is self.root or not isinstance(node, ast.Name) else node


def _reuse(expr: str, defs: dict[str, str], me: str) -> str:
    try:
        tree = _parse(expr)
        tr = _Reuse(defs, me, tree)
        new = tr.visit(tree)
        return ast.unparse(new) if tr.hit else expr
    except Exception:
        return expr


def validate(items, units: dict[str, str]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Dry-runs every formula against the known concepts and their units. -> (usable items, [(key, reason)])."""
    items, folded = _fold_growth_keys(items)
    ok, rejected, seen = [], list(folded), set()
    env = {}
    for c, u in units.items():                           # u: "USD" or ("USD", 1 = flow over the period)
        nm, fl = (u, 0) if isinstance(u, str) else (u[0], int(u[1]))
        env[c] = (1.0, _UNIT.get(nm, {}), fl)
        env["prev_" + c] = (1.0, _UNIT.get(nm, {}), fl)
    defs: dict[str, str] = {}                           # formula text -> key of the line that has it (see _reuse)
    concepts = set(units)                               # grows with every accepted item key, so avg(common_equity) works
    vkeys: set[str] = set()                             # keys of valuation lines: the AI's flag, or any per-share / share-count result,
    for raw in (items or [])[:MAX_ITEMS + 20]:
        key = str((raw or {}).get("key", "?")) if isinstance(raw, dict) else "?"
        try:
            it = _clean(raw, seen)
            written = it["expr"]
            it["expr"] = _reuse(written, defs, it["key"])
            node = _ExpandAvg(concepts).visit(_parse(it["expr"]))
            pruned = _prune(node, set(env))
            if pruned is None:
                unknown = sorted(n for n in _names(node) if n not in env)
                raise FormulaError("unknown concept or key: " + ", ".join(unknown[:3]))
            ast.fix_missing_locations(pruned)
            _, unit, tm = _ev(pruned, env)
            if unit != _KIND_UNIT[it["kind"]]:
                raise FormulaError(f"the formula gives {_unit_name(unit)} but kind={it['kind']} needs {_unit_name(_KIND_UNIT[it['kind']])}")
            if it["kind"] in RATIO_KINDS and tm not in (None, -1, 0, 1):
                raise FormulaError("the formula multiplies period flows together")
            if not it.get("valuation") and (("shares" in (unit or {})) or (_names(pruned) & vkeys)):
                it["valuation"] = True                  # decided by units and dependencies, so the section never depends on the AI's flag
            if it.get("valuation"):
                vkeys.add(it["key"])
            it["_ast"] = pruned
            ok.append(it)
            seen.add(it["key"])
            defs[_nx(written)] = defs[_nx(it["expr"])] = it["key"]
            env[it["key"]] = (1.0, _KIND_UNIT[it["kind"]], 0 if it["kind"] in RATIO_KINDS else (tm or 0))
            env["prev_" + it["key"]] = env[it["key"]]
            concepts.add(it["key"])
        except FormulaError as e:
            rejected.append((key, str(e)))
        if len(ok) >= MAX_ITEMS:
            break
    return ok, rejected


def _unit_name(u: dict | None) -> str:
    if u is None:
        return "unknown units"
    return "a ratio" if not u else "*".join(f"{k}^{v}" if v != 1 else k for k, v in sorted(u.items()))


# ════════════════════════════════════════════════════════════════════
# 3. CATALOG: what each company reports (shown to the AI) and the stored plans
# ════════════════════════════════════════════════════════════════════
_DDL = "CREATE TABLE IF NOT EXISTS metric_plans (scope TEXT PRIMARY KEY, plan TEXT NOT NULL, made TEXT NOT NULL, source TEXT NOT NULL)"
PLAN_VERSION = 13
PLAN_MIN_VERSION = 12      # a stored plan of this version or newer is still used: a version bump never forces a (costly) AI replan
REFINE_ROUNDS = 2
PLAN_DAYS = float(model._env("METRIC_PLAN_DAYS", "45") or 45)


def _init() -> None:
    facts.init()                                         # adds the flow column to an older database
    with model.db() as c:
        c.execute(_DDL)
        try:                                             # a facts table made before the flow flag (an older facts.py)
            c.execute("ALTER TABLE facts ADD COLUMN flow INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass


def _fmt_catalog_value(v: float, unit: str) -> str:
    if unit == "USD":
        return f"{v:,.0f}M" if abs(v) >= 10 else f"{v:,.2f}M"
    if unit == "shares":
        return f"{v:,.1f}M sh"
    if unit == "USD/shares":
        return f"{v:.2f}/sh"
    return f"{v:.4f}"


def _catalog(tickers: list[str], per_ticker: int = 230) -> tuple[dict[str, list], dict[str, str]]:
    """({ticker: [(concept, unit, value, period)]}, {concept: unit}) from the latest stored annual period (else quarter)."""
    _init()
    sql = ("SELECT f.ticker, f.form_type, x.concept, x.unit, x.period, x.value, x.is_prior, x.flow FROM facts x JOIN filings f ON f.id=x.filing_id "
           f"WHERE f.ticker IN ({','.join('?' * len(tickers))}) AND (x.verified IS NULL OR x.verified=1)")
    with model.db() as c:
        rows = [tuple(r) for r in c.execute(sql, [t.upper() for t in tickers]).fetchall()]
    out: dict[str, list] = {}
    units: dict[str, tuple] = {}
    for t in {r[0] for r in rows}:
        mine = [r for r in rows if r[0] == t]
        form = "10-K" if any(r[1] == "10-K" for r in mine) else "10-Q"
        mine = [r for r in mine if r[1] == form]
        period = max((r[4] for r in mine if not r[6]), default=None)
        if period is None:
            continue
        best = {}
        for r in mine:
            if r[4] == period and (r[2] not in best or not r[6]):
                best[r[2]] = r
        for r in best.values():
            units[r[2]] = (r[3] or "USD", max(int(r[7] or 0), units.get(r[2], ("", 0))[1]))
        non_usd = sorted([r for r in best.values() if (r[3] or "USD") != "USD"], key=lambda r: r[2])
        usd = sorted([r for r in best.values() if (r[3] or "USD") == "USD"], key=lambda r: -abs(r[5]))[:per_ticker]
        out[t] = [(r[2], r[3] or "USD", r[5], r[4]) for r in non_usd + usd]
    for r in rows:                                     # units of every concept any period of any company has (formulas may use older ones)
        units.setdefault(r[2], (r[3] or "USD", int(r[7] or 0)))
    return out, units


def _all_concepts(tickers: list[str]) -> dict[str, list[str]]:
    """Every concept name (no values) stored for each company in its latest annual or quarterly period."""
    _init()
    out = {}
    with model.db() as c:
        for t in tickers:
            r = c.execute("SELECT DISTINCT x.concept FROM facts x JOIN filings f ON f.id=x.filing_id WHERE f.ticker=? "
                          "AND (x.verified IS NULL OR x.verified=1) ORDER BY x.concept", (t.upper(),)).fetchall()
            out[t] = [x[0] for x in r]
    return out


def _catalog_text(tickers, cat) -> str:
    lines = []
    for t in tickers:
        if t not in cat:
            continue
        p = facts.profile(t)
        head = f"## {t} - {p.get('name') or t}; SEC industry: {p.get('sic_desc') or 'unknown'}; latest period {cat[t][0][3] if cat[t] else '?'}"
        lines.append(head)
        lines.append("; ".join(f"{c}={_fmt_catalog_value(v, u)}" for c, u, v, _ in cat[t]))
    return "\n".join(lines)


_SCHEMA = ('{"items": [{"key": "net_margin", "label": "Net margin", "expr": "NetIncomeLoss / Revenues", "kind": "pct", '
           '"direction": 1, "area": "Profitability", "tier": 1, "chart": true, "valuation": false, "growth": false, "growth_direction": 0, "headline": false, "summary": true}]}')

_RULES = (
    "FORMULA RULES\n"
    "- A formula uses ONLY: concept names exactly as listed above, numbers, + - * /, parentheses, and coalesce(a, b, ...) "
    "(first value that exists), abs(), max(), min(). It may also use the key of an EARLIER item.\n"
    "- Never negate a concept (no leading minus): XBRL values are already signed as reported, and a flipped sign turns an expense into "
    "a gain. Use subtraction only to combine different lines.\n"
    "- In coalesce(...) put the most specific, most complete measure first and list only alternatives that mean the same thing.\n"
    "- Companies tag the same thing differently, so use coalesce(...) over the alternatives you see, e.g. "
    "coalesce(Revenues, RevenueFromContractWithCustomerExcludingAssessedTax). Write ONE formula per metric that works for every "
    "company where possible; a metric a company cannot support simply shows n/a for it.\n"
    "- avg(Concept) is the average of a balance at the start and the end of the period (previous year-end and this year-end; for a "
    "quarter the quarter-end balance). Use it for returns, as analysts do: return on equity = net income / avg(StockholdersEquity), "
    "return on assets = net income / avg(Assets). A literal 0 is allowed inside coalesce, e.g. coalesce(PreferredStockValue, 0).\n"
    "- Common shareholders: where the company has preferred stock, return on equity and book value per share belong to common "
    "equity: use NetIncomeLossAvailableToCommonStockholdersBasic when the data has it, and subtract the preferred stock carrying "
    "value from equity (StockholdersEquity - coalesce(PreferredStockValue, 0)); the label then says return on common equity.\n"
    "- Loans: 'total loans' is loans BEFORE the allowance for credit losses (the figure banks report as Loans, e.g. "
    "LoansAndLeasesReceivableNetOfDeferredIncome or the gross amount), never a figure net of the allowance. The loan-to-deposit ratio is "
    "those loans divided by deposits, and every company must use the same definition.\n"
    "- Ratios are written as plain fractions (NetIncomeLoss / Revenues); code converts kind=pct to percent.\n"
    "- Units must be consistent: money (USD) / money = ratio; USD / shares = per-share. kind: money (US$ millions) | pct | x "
    "(a multiple such as debt / equity) | eps (US$ per share) | count (millions of shares) | days (a number of days).\n"
    "- A metric built from other plan lines MUST use their keys, never repeat their tags: free_cash_flow = operating_cash_flow - capex, net_cash = total_cash - total_debt, "
            "a margin = profit_key / revenue. The same quantity must come from the same tags everywhere.\n"
            "- A ratio must use the WHOLE base: net interest margin is net interest income over ALL average interest-earning assets (cash and deposits with banks, "
            "securities, trading assets, loans, resale agreements); if the tags cannot form the whole base, leave the ratio out instead of using a part of it.\n"
            "- Total loans of a bank: filings print loans INCLUDING loans held for sale and loans at fair value, so add those optional "
            "components (coalesce(tag, 0)) to loans at amortized cost; a loan-to-deposit ratio uses that total.\n"
            "- Quarterly values are single quarters. Code annualises flow-over-balance ratios (return on equity, turnover) automatically on a "
    "quarterly basis and later formulas see the annualised value, so write days as 365 / turnover, never 91 / ...; never annualise "
    "yourself. A formula may not add a period flow (revenue, profit, expense) to a balance (assets, debt).\n"
    "- direction: 1 higher is better, -1 lower is better, 0 informational. It applies to ratios (pct / x) only: money, share-count "
    "and per-share lines are levels and are never rated (code sets their direction to 0).\n"
    "- Never create a key that ends in _growth or _qoq: those names are reserved for the automatic growth columns. "
    "Set growth=true on the base line instead.\n"
    "- growth=true adds year-on-year growth automatically (do not write growth formulas yourself). Use it only on the 6-8 lines whose "
    "growth tells an analyst something (revenue, profit, key volumes), not on every line. growth_direction says whether faster "
    "growth is good (1: revenue, profit, deposits), bad (-1: expenses, provisions) or neutral (0: sizes such as assets or derivatives).\n"
    "- Honesty: a label must name exactly what the formula measures. If the standard measure is not in the data (for example a "
    "regulatory capital ratio), leave the metric out - NEVER substitute another formula and call it a proxy or approximation.\n"
    "- A metric compared across companies must be the same measure for each: inside coalesce(...) list only tags that mean the same "
    "thing.\n"
    "- List the items in order of importance within each tier (most important first); code trims the tables from the end. Tier 1 MUST "
    "include, whenever the company reports them: revenue, the headline profit line, net income, diluted EPS, the return ratio (return on "
    "equity or on common equity), and the main sector measures.\n"
    "- tier: 1 = the 8-14 CORE lines an analyst of this industry checks first (size, every profit margin the company reports, returns, "
    "balance-sheet strength, the measures specific to this business); 2 = supporting lines; 3 = detail (inputs, balance-sheet lines, "
    "rarely read items). Tier 1 and 2 fill the report tables, tier 3 only appears in the appendix, so keep tier 1+2 to about 28 lines.\n"
    "- chart=true on at most 6 ratios (kind pct) most worth plotting over time, most important first - include the whole margin "
    "ladder the company reports (gross, operating, pre-tax, net) - and on at most 3 money lines (for example operating income, net "
    "income, gross profit) that should be plotted as bars.\n"
    "- If the company reports no gross profit or operating income (banks, insurers, brokers), use the closest reported subtotal "
    "(for example income before income taxes) with its own key and label, and its margin over revenue.\n"
    "- A literal 0 in coalesce(..., 0) is ONLY for a genuinely optional extra term (an extra debt line). Never use it for a main "
    "balance or flow: if the company reports the tag in some periods and not others, code treats the 0 as missing data. Never subtract "
    "two different tags that may not both be reported (a write-off tag minus a net-write-off tag); use one tag for the measure, or both "
    "tags only when each is reported for every company.\n"
    "- A ratio of two amounts the company reports as a percentage in its own filings (loan-to-deposit, payout, CET1) uses kind=pct, not x.\n"
    "- Net cash or net debt must count ALL cash-like holdings the company reports: cash and equivalents PLUS short-term investments and "
    "marketable securities (any such tag in the data), minus debt. Never use cash alone when marketable securities are reported.\n"
    "- Per-share measures (book value, tangible book value) divide by the PERIOD-END share count when the company reports it "
    "(CommonStockSharesOutstanding): coalesce(CommonStockSharesOutstanding, EntityCommonStockSharesOutstanding). The cover-page count is dated "
    "weeks after the period and is only the fallback.\n"
    "- Common equity = total equity minus ALL preferred stock. Look through every concept name containing 'Preferred' in each company's "
    "data (PreferredStockValue, PreferredStockIncludingAdditionalPaidInCapital, PreferredStockLiquidationPreferenceValue ...) and "
    "coalesce them; a company that reports no such tag at all is treated as having none.\n"
    "- A regulatory ratio (Tier 1 leverage, supplementary leverage, CET1, liquidity coverage) uses ONLY the tag the company files for that "
    "ratio. Never rebuild it from other tags (Tier 1 capital / assets is not the Tier 1 leverage ratio); if a company does not file it, "
    "leave that company out.\n"
    "- Never put a regulatory MINIMUM or requirement (a tag containing Minimum, Required, WellCapitalized) inside coalesce(...) as a "
    "fallback for the company's ACTUAL ratio, and never use a past-due percentage as a non-performing ratio.\n"
    "- Return on equity and EPS are core for every company that reports them. A bank or insurer needs: return on common equity "
    "(net income to common / avg common equity), return on tangible common equity when goodwill and intangibles are reported, diluted EPS, "
    "book value and tangible book value per share, and the efficiency ratio.\n"
    "- Net interest margin = net interest income / interest-earning assets, never / total assets; if earning assets are not in the "
    "data, leave it out. Never put a different measure inside coalesce(...) as a fallback (a leverage ratio is not CET1; a reserve "
    "ratio on one loan book is not on another).\n"
    "- valuation=true on the lines that describe shares, per-share value, capital returned to shareholders and valuation, built ONLY from "
    "the filings (there is no market share price in the data): shares outstanding (EntityCommonStockSharesOutstanding, the cover-page "
    "count) and diluted shares, book value and tangible book value per share, EPS, dividends per share, payout ratio, buybacks, "
    "dividends paid, the market value of the public float (EntityPublicFloat: shares held by non-affiliates, measured at the end of the "
    "second fiscal quarter, annual only) and measures built on it, such as public float to net income and public float to equity "
    "(label them exactly that, never as a price or a market capitalisation), and buybacks as a share of the public float. These lines "
    "appear in their own valuation section, so give them any tier.\n"
    "- headline=true on the 5-7 core lines of the company (they open every table); summary=true on at most 6 items that tell the "
    "story in one sentence.\n"
    "- area: a short group name such as Profitability, Growth, Balance sheet, Cash generation, Efficiency, Credit quality, "
    "Capital, Per share, Shareholder returns.\n"
    "- For these items use EXACTLY these keys when the company reports them: revenue, net_income, operating_income, "
    "gross_profit, operating_cash_flow, total_assets, total_equity.\n")


def _propose_prompt(tickers, cat) -> str:
    return ("You are the chief metrics analyst of an SEC-filings analysis system. Decide which financial metrics matter for the "
            "companies below and define each as a formula over the XBRL concepts they report (listed with their latest values).\n"
            "Think like an equity analyst who covers this industry: what do investors, lenders and regulators watch for a business like "
            "this? Cover growth, profitability, returns, balance-sheet strength, efficiency, per-share data, capital returned to "
            "shareholders, and every measure specific to this kind of business that the data supports (for example capital adequacy, "
            "credit quality and funding for lenders; claims and reserves for insurers; inventory and working capital for retailers). "
            "\n\nANALYST PLAYBOOK (guidance for what analysts treat as core; adapt it to what this company actually reports and add what it omits):\n"
            "- Every company: revenue, net income, diluted EPS, total assets, equity, and growth of revenue and profit. Wherever the company reports them, "
            "ALWAYS include the full margin ladder: gross profit and gross margin, operating income and operating margin, pre-tax income, net margin; "
            "plus ROE, ROA and, ONLY for businesses whose cash flow reflects their operations, operating cash flow, free cash flow (operating cash "
            "flow minus capital expenditure) and FCF margin. Banks, insurers, brokers and other financial firms do NOT get cash-flow lines: "
            "their operating cash flow swings with loans, deposits and trading and says nothing about performance.\n"
            "- Valuation and share trends (all companies, from the filings only): shares outstanding and its trend (buybacks shrink it), book value "
            "and tangible book value per share, EPS, dividends per share and payout, buybacks, and the public-float based measures.\n"
            "- Semiconductors / hardware / software / internet: R&D and SG&A intensity, operating leverage, inventory turns and days, free cash "
            "flow margin, stock-based compensation % of revenue, net cash, capex intensity.\n"
            "- Automotive and industrials: gross and operating margin, inventory turns, cash conversion cycle, capex intensity, free cash flow, "
            "net debt, interest coverage, warranty cost % of revenue, R&D intensity.\n"
            "- Banks and brokers: net interest income, non-interest income, efficiency ratio, return on equity and on assets, net interest margin "
            "(on earning assets), CET1 and leverage ratios (only if the exact tag exists), loan-to-deposit, provision for credit losses, "
            "net charge-offs, allowance coverage, book value per share, payout. No gross profit or operating income: use income before taxes.\n"
            "- Insurers: premiums earned, net investment income, loss ratio, expense ratio and combined ratio (from losses, expenses and "
            "premiums), reserves, book value per share, return on equity.\n"
            "- Retail and consumer: gross margin, SG&A %, inventory turns, operating margin, free cash flow, net debt, lease-adjusted leverage.\n"
            "- Utilities, energy, REITs, healthcare, pharma: capital intensity and depreciation, interest coverage, debt to equity, dividends and "
            "payout, FFO or operating cash flow, R&D intensity and gross margin for pharma, operating margin, reserves and production for energy.\n"
            "Leave out metrics that are not meaningful for the business (for example operating cash flow or free cash flow for a bank "
            "or insurer, whose cash flows are dominated by deposits, loans and investments). Include both the underlying lines "
            "(for example revenue, deposits) and the ratios. Aim for 25-45 items; use the same metric definitions for all companies "
            "so they can be compared.\n\n"
            + _RULES + f"\nCOMPANIES AND THEIR AVAILABLE DATA\n{_catalog_text(tickers, cat)}\n\n"
            f"Reply with ONLY JSON in this shape (one example item shown): {_SCHEMA}\nJSON:")


def _refine_prompt(tickers, cat, items, rejected, coverage) -> str:
    cur = "\n".join(f"{i['key']} | {i['label']} | {i['expr']} | kind={i['kind']} | dir={i['direction']} | area={i['area']} | "
                    f"tier={i['tier']} chart={i['chart']} growth={i['growth']} headline={i['headline']} summary={i['summary']}" for i in items)
    rej = "\n".join(f"- {k}: {why}" for k, why in rejected) or "(none)"
    cov = "\n".join(f"- {t}: computed {len(c['ok'])}/{len(items)}; NOT computable: {', '.join(c['missing']) or 'none'}"
                    for t, c in coverage.items())
    return ("You proposed the metric plan below. Review it for coverage and correctness, then return the FINAL plan.\n"
            "1) Fix or drop items whose formula was rejected (reason given) and items that no company can compute.\n"
            "2) Where a company cannot compute a metric because it tags the input differently, extend the formula with "
            "coalesce(...) over the alternatives you can see in its data.\n"
            "3) Every tier-1 line must be computable for every company; repair the formula or move the line to tier 3 / drop it.\n"
            "4) Ask yourself what an analyst covering these companies would still miss, and add any important metric that the "
            "data supports (check the concept list). Remove anything not meaningful for the business.\n\n"
            + _RULES + f"\nCURRENT PLAN\n{cur}\n\nREJECTED FORMULAS\n{rej}\n\nCOVERAGE (latest period)\n{cov}\n\n"
            f"COMPANIES AND THEIR AVAILABLE DATA\n{_catalog_text(tickers, cat)}\n\n"
            f"Reply with ONLY JSON in the same shape as before ({{\"items\": [...]}}), the complete final list.\nJSON:")


def _ask(prompt: str) -> str:
    """The language model call (replaceable in tests). Plans are long, so the output limit is raised."""
    key = model._env("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in .env")
    llm = model.LLMClient(api_key=key, max_tokens=int(model._env("PLAN_MAX_TOKENS", "7000") or 7000))
    for wait in (0, 20, 45, 90):                          # a rate limit (429) or a busy model usually clears within a minute or two
        if wait:
            time.sleep(wait)
        try:
            return llm.chat(prompt, use_calculator=False)
        except Exception as e:
            if wait == 90 or not any(s in str(e).lower() for s in ("429", "rate", "overload", "timeout", "temporarily", "503", "502")):
                raise
            log.warning("metric planning call failed (%s) - retrying in %ss", str(e)[:100], {0: 20, 20: 45, 45: 90}[wait])
    raise RuntimeError("unreachable")


def _salvage_items(text: str) -> list:
    """The objects of the model's "items" list that parse cleanly, up to the first malformed spot (the reply was cut off or has a
    stray character): one bad character must not throw away a long, mostly good plan."""
    m = re.search(r'"items"\s*:\s*\[', text or "")
    if not m:
        return []
    dec, i, out = json.JSONDecoder(), m.end(), []
    while True:
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text) or text[i] != "{":
            return out
        try:
            obj, i = dec.raw_decode(text, i)
        except ValueError:
            return out
        if isinstance(obj, dict):
            out.append(obj)


def _parse_items(text: str) -> list:
    try:
        m = re.search(r"\{.*\}", text or "", re.S)
        data = json.loads(m.group(0)) if m else {}
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError("no items in the model reply")
        return items
    except ValueError as e:                                # malformed JSON (json.JSONDecodeError is a ValueError)
        items = _salvage_items(text)
        if len(items) < 3:
            raise
        log.warning("model reply was not valid JSON (%s) - kept the %d items before the error", str(e)[:80], len(items))
        return items


# a last resort so a report is never empty when the model is unreachable: five generic lines, clearly flagged
_FALLBACK = [
    {"key": "revenue", "label": "Revenue", "kind": "money", "direction": 0, "area": "Growth", "growth": True, "headline": True, "summary": True,
     "expr": "coalesce(RevenuesNetOfInterestExpense, Revenues, RevenueFromContractWithCustomerExcludingAssessedTax, SalesRevenueNet)"},
    {"key": "net_income", "label": "Net income", "kind": "money", "direction": 0, "area": "Profitability", "growth": True, "headline": True,
     "summary": True, "expr": "coalesce(NetIncomeLoss, ProfitLoss)"},
    {"key": "total_assets", "label": "Total assets", "kind": "money", "direction": 0, "area": "Balance sheet", "headline": True, "expr": "Assets"},
    {"key": "total_equity", "label": "Total equity", "kind": "money", "direction": 0, "area": "Balance sheet", "headline": True,
     "expr": "coalesce(StockholdersEquity, StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest)"},
    {"key": "net_margin", "label": "Net margin", "kind": "pct", "direction": 1, "area": "Profitability", "summary": True, "expr": "net_income / revenue"},
]

_PLANS: dict[str, dict] = {}            # in-process cache of finished plans


def _scope(tickers) -> str:
    return ",".join(sorted({t.upper() for t in tickers}))


def _eval_items(items: list[dict], vals: dict, basis: str) -> dict:
    """Raw evaluation of every item on one set of facts -> {key: (value, unit dict, time exponent)} (no averaging; used for avg(key))."""
    env = {c: (v, _UNIT.get(u, {}), fl) for c, (v, u, fl) in vals.items()}
    res = {}
    for it in items:
        try:
            v, _, tm = _ev(it["_ast"], env)
        except FormulaError:
            v, tm = None, 0
        if v is not None and not math.isfinite(v):
            v = None
        ratio = it["kind"] in RATIO_KINDS
        env[it["key"]] = (v, _KIND_UNIT[it["kind"]], 0 if ratio else (tm or 0))
        res[it["key"]] = env[it["key"]]
    return res


def _pin_map(items: list[dict], data: dict, t: str) -> dict[str, str]:
    """For each top-level coalesce(...) line, the ONE alternative (tag) this company reports in the most periods. Using it for every
    period keeps a series on one definition: a company that tags dividends under one concept in 2022 and another from 2023 would
    otherwise show $13.6B, then $1.5B."""
    periods = [p for (tk, p) in data if tk == t]
    pin: dict[str, str] = {}
    for it in items:
        node = it["_ast"]
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "coalesce"):
            continue
        args = [a for a in node.args if not isinstance(a, ast.Constant)]
        if len(args) < 2:
            continue
        counts = []
        for a in args:
            n = 0
            for p in periods:
                env = {c: (v, _UNIT.get(u, {}), fl) for c, (v, u, fl) in data[(t, p)].items()}
                try:
                    n += _ev(a, env)[0] is not None
                except FormulaError:
                    pass
            counts.append(n)
        best = max(range(len(args)), key=lambda i: (counts[i], -i))
        if counts[best] > 0:
            pin[it["key"]] = ast.unparse(args[best])
    return pin


def _evaluate(items: list[dict], vals: dict, basis: str, trace: dict | None = None, prev: dict | None = None,
              known: set[str] | None = None, pin: dict[str, str] | None = None) -> dict[str, float | None]:
    """Computes every item for one company and period. vals: {concept: (value, unit, flow)}.
    Ratios of a period flow to a balance (return on equity, turnover) are annualised on a quarterly basis automatically, and
    later formulas see the annualised value. trace (optional) records which coalesce(...) alternative the data actually used."""
    env = {c: (v, _UNIT.get(u, {}), fl) for c, (v, u, fl) in vals.items()}
    # balances at the start of the period for avg(...): the previous year-end on an annual basis; a quarter uses its own period-end balance
    for c, (v, u, fl) in (vals if prev is None and basis == "10-Q" else (prev or {})).items():
        env["prev_" + c] = (v, _UNIT.get(u, {}), fl)
    if prev is not None or basis == "10-Q":                                  # avg(item key): that item as of the start of the period
        src = vals if prev is None else prev
        penv = _eval_items(items, src, basis)
        for k, (v, u, fl) in penv.items():
            env.setdefault("prev_" + k, (v, u, fl))
    out: dict[str, float | None] = {}
    for it in items:
        _ZERO_FILL.clear()
        _REAL[0] = 0
        try:
            v, _, tm = _ev(it["_ast"], env)
        except FormulaError:
            v, tm = None, 0
        if v is not None and _REAL[0] == 0:
            v = None                                          # built only from fallback zeros: the company reports none of its inputs
        pinned = False
        node0 = it["_ast"]
        if pin and it["key"] in pin and isinstance(node0, ast.Call) and isinstance(node0.func, ast.Name) and node0.func.id == "coalesce":
            pa = next((a for a in node0.args if ast.unparse(a) == pin[it["key"]]), None)
            if pa is not None:
                try:
                    pv, _pu, ptm = _ev(pa, env)
                except FormulaError:
                    pv = None
                if pv is not None:
                    v, tm, pinned = pv, ptm, True
                    if trace is not None:
                        trace[it["key"]] = pin[it["key"]]
        if v is not None and known and (_ZERO_FILL & known) and not pinned:
            v = None      # a 0 stood in for a value the company reports in other periods (a missing tag), so the result would be wrong
        node = it["_ast"]
        if not pinned and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "coalesce":
            for a in node.args:
                try:
                    if _ev(a, env)[0] is not None:
                        if isinstance(a, ast.Constant) and a.value == 0:
                            v = None                                           # a metric that is only the fallback 0 is "not reported", not zero
                        elif trace is not None:
                            trace[it["key"]] = ast.unparse(a)
                        break
                except FormulaError:
                    continue
        if v is not None and not math.isfinite(v):
            v = None
        ratio = it["kind"] in RATIO_KINDS
        if v is not None and ratio and basis == "10-Q" and tm:
            v *= 4.0 ** tm                                   # a quarter's flow over a balance -> annual basis
        env[it["key"]] = (v, _KIND_UNIT[it["kind"]], 0 if ratio else (tm or 0))
        out[it["key"]] = v * 100.0 if (v is not None and it["kind"] == "pct") else v
    return out


def _coverage(items, tickers, basis="10-K") -> dict:
    """Which items can be computed for each company in its latest stored period (used by the AI's second pass)."""
    cov = {}
    for t in tickers:
        for b in (basis, "10-Q" if basis == "10-K" else "10-K"):
            df = _load(b, [t])
            if df:
                period = max(p for (tk, p) in df if tk == t)
                res = _evaluate(items, df[(t, period)], b, prev=df.get((t, prev_year(period))), known=_known(df, t, period))
                cov[t] = {"ok": [k for k, v in res.items() if v is not None], "missing": [k for k, v in res.items() if v is None]}
                break
        else:
            cov[t] = {"ok": [], "missing": [i["key"] for i in items]}
    return cov


def plan_for(tickers: list[str], force: bool = False) -> dict:
    """{'items': [...], 'source': 'ai'|'cached'|'fallback', 'note': str} for a group of companies. Never raises."""
    tickers = sorted({t.upper() for t in tickers})
    scope = _scope(tickers)
    if not force and scope in _PLANS:
        return _PLANS[scope]
    _init()
    cat, units = _catalog(tickers)
    if not cat:
        return {"items": [], "source": "none", "note": "No XBRL facts are stored for these companies yet."}
    if not force:
        with model.db() as c:
            r = c.execute("SELECT plan, made, source FROM metric_plans WHERE scope=?", (scope,)).fetchone()
        if r and (time.time() - float(r["made"])) < PLAN_DAYS * 86400:
            try:
                data = json.loads(r["plan"])
                if int(data.get("version") or 0) >= PLAN_MIN_VERSION:
                    items, _rej = validate(data["items"], units)
                    if items:
                        _PLANS[scope] = {"items": items, "source": "cached", "note": data.get("note", "")}
                        return _PLANS[scope]
            except Exception as e:
                log.warning("stored metric plan unusable (%s) - planning again", e)
    note, source = "", "ai"
    try:
        for _try in range(3):                                            # a reply that cannot be read at all is asked for again
            try:
                items, rejected = validate(_parse_items(_ask(_propose_prompt(tickers, cat))), units)
                break
            except ValueError as e:
                log.warning("metric proposal unreadable (%s) - asking again", str(e)[:100])
                if _try == 2:
                    raise
        for _round in range(REFINE_ROUNDS):                              # coverage review by the AI (up to two rounds)
            try:
                cov = _coverage(items, tickers)
                if _round and all(len(c["ok"]) >= 0.8 * len(items) for c in cov.values()):
                    break
                final, rejected = validate(_parse_items(_ask(_refine_prompt(tickers, cat, items, rejected, cov))), units)
                if len(final) >= max(5, len(items) // 2):
                    items = final
            except Exception as e:
                log.warning("metric plan review skipped: %s", e)
                break
        if len(items) < 3:
            raise ValueError(f"only {len(items)} usable metric(s) in the model's plan")
        try:                                                              # the numbers themselves: one company's tag covering only part of the business
            items, vnotes = value_audit(items, tickers, units)
            for line in vnotes:
                log.info("metric value audit: %s", line)
        except Exception as e:
            log.warning("metric value audit skipped: %s", e)
        try:                                                              # independent check that every formula measures what its label says
            items, removed = audit_plan(items, tickers, units)
            for line in removed:
                log.info("metric audit: %s", line)
        except Exception as e:
            log.warning("metric audit skipped: %s", e)
        try:                                                              # standard measures of the industry that the plan forgot
            items, added = checklist_repair(items, tickers, cat, units)
            for line in added:
                log.info("metric checklist: %s", line)
        except Exception as e:
            log.warning("metric checklist skipped: %s", e)
        for _gap_round in range(2):                                       # same measure for every company (different tags, one metric)
            try:
                items, fixed = repair_gaps(items, tickers, cat, units)
                for line in fixed:
                    log.info("metric gap repair: %s", line)
                if not fixed:
                    break
            except Exception as e:
                log.warning("metric gap repair skipped: %s", e)
                break
    except Exception as e:
        log.warning("AI metric planning failed (%s) - using the basic fallback lines", e)
        items, _ = validate(_FALLBACK, units)
        source, note = "fallback", ("The AI could not plan the metrics for this report (" + str(e)[:120] + "), so only basic lines "
                                    "(revenue, net income, assets, equity, net margin) are shown. Try again in a moment.")
    result = {"items": items, "source": source, "note": note}
    _PLANS[scope] = result
    if source == "ai":
        try:
            slim = [{k: v for k, v in i.items() if k != "_ast"} for i in items]
            with model.db() as c:
                c.execute("INSERT OR REPLACE INTO metric_plans(scope, plan, made, source) VALUES (?,?,?,?)",
                          (scope, json.dumps({"version": PLAN_VERSION, "items": slim, "note": note}), str(time.time()), source))
        except Exception as e:
            log.warning("could not store the metric plan: %s", e)
    return result


def _gap_prompt(tickers, items, cat, gaps, fit: str = "") -> str:
    cur = "\n".join(f"{i['key']} | {i['label']} | kind={i['kind']} | {i['expr']}" for i in items)
    lacking = sorted({t for _, (_, miss) in gaps.items() for t in miss})
    allc = _all_concepts(lacking)
    names = "\n".join(f"{t}: " + ", ".join(allc.get(t, [])) for t in lacking)
    lines = "\n".join(f"- {k}: can be computed for {', '.join(ok) or 'nobody'}; NOT for {', '.join(miss)}" for k, (ok, miss) in gaps.items())
    return ("GAP REPAIR. The metric plan below is meant to compare companies, but some core lines are missing for some of them because "
            "the companies tag the same thing differently.\n"
            "1) For each gap, rewrite the formula so it works for every company, using coalesce(...) over the concepts each company actually "
            "reports (see the data below). Keep the same measure: only add alternatives that mean exactly the same thing as the label.\n"
            "2) If two items measure the same thing under different names (for example 'Total debt' and 'Long-term debt'), list the one to "
            "remove under merge and make the kept item's formula cover both companies.\n"
            "3) If a company really does not report the measure, leave it alone.\n\n"
            + _RULES + f"\nPLAN\n{cur}\n\nGAPS\n{lines}\n\n"
            f"EVERY CONCEPT NAME THE COMPANIES WITH GAPS REPORT (choose the right alternative from this list)\n{names}\n\n"
            + (f"TAGS WHOSE VALUES WOULD MAKE THE MISSING COMPANY MATCH THE OTHERS (found by code from the numbers; prefer these when their names fit the label)\n{fit}\n\n" if fit else "")
            +
            f"COMPANIES AND THEIR AVAILABLE DATA\n{_catalog_text(tickers, cat)}\n\n"
            'Reply with ONLY JSON: {"fixes": [{"key": "...", "expr": "..."}], "merge": [{"keep": "...", "drop": "..."}]}\nJSON:')


def repair_gaps(items: list[dict], tickers: list[str], cat: dict, units: dict) -> tuple[list[dict], list[str]]:
    """One AI round for core/supporting lines that some companies can compute and others cannot (different tags for the same thing).
    Only formulas change; a fix that fails validation or computes for fewer companies is discarded."""
    if len(tickers) < 2:
        return items, []
    cov = _coverage(items, tickers)
    gaps = {}
    for i in items:
        if i["tier"] > 2:
            continue
        ok = [t for t in tickers if i["key"] in cov[t]["ok"]]
        if ok and len(ok) < len(tickers):
            gaps[i["key"]] = (ok, [t for t in tickers if t not in ok])
    if not gaps:
        return items, []
    try:
        fit = _fit_candidates(items, list(gaps), _latest_by_company(items, tickers))
    except Exception:
        fit = ""
    m = re.search(r"\{.*\}", _ask(_gap_prompt(tickers, items, cat, dict(list(gaps.items())[:20]), fit)) or "", re.S)
    data = json.loads(m.group(0)) if m else {}
    raw = [{k: v for k, v in i.items() if k != "_ast"} for i in items]
    by_key = {r["key"]: r for r in raw}
    orig_exprs = {r["key"]: r["expr"] for r in raw}
    orig_raw = {r["key"]: dict(r) for r in raw}                   # untouched copies: a rejected repair never costs a metric
    log_ = []
    for f in (data.get("fixes") or [])[:20]:
        r = by_key.get(str((f or {}).get("key")))
        if r and isinstance(f.get("expr"), str) and f["expr"].strip() and f["expr"].strip() != r["expr"]:
            r["expr"] = f["expr"].strip()
            log_.append(f"{r['key']}: formula widened to cover every company")
    log_ += _propagate(raw, orig_exprs)
    for mg in (data.get("merge") or [])[:10]:
        k, d = str((mg or {}).get("keep")), str((mg or {}).get("drop"))
        if k in by_key and d in by_key and k != d:
            by_key.pop(d)
            log_.append(f"{d}: merged into {k}")
    new_items, rej = validate([r for r in raw if r["key"] in by_key], units)
    if not new_items:
        return items, []
    if rej:                                                        # a repair that does not validate: keep the earlier formula
        back = [dict(orig_raw[k]) for k, _ in rej if k in orig_raw and k in by_key]
        if back:
            again, rej2 = validate([{k: v for k, v in i.items() if k != "_ast"} for i in new_items] + back, units)
            if again:
                order = {i["key"]: n for n, i in enumerate(items)}
                new_items = sorted(again, key=lambda i: order.get(i["key"], 999))
                kept = {i["key"] for i in new_items}
                log_ += [f"{k}: repair rejected, the earlier formula is kept" for k, _ in rej if k in kept]
                rej = rej2
    new_cov = _coverage(new_items, tickers)
    before = sum(len(c["ok"]) for c in cov.values())
    after = sum(len(c["ok"]) for c in new_cov.values())
    if after < before - 2 * len(rej) - 3:                         # a repair that loses more than it gains is discarded
        return items, ["gap repair discarded: it reduced coverage"]
    return new_items, log_ + [f"{k}: removed after the repair ({why})" for k, why in rej]


def _audit_prompt(tickers, items, latest_vals) -> str:
    cur = "\n".join(f"{i['key']} | {i['label']} | kind={i['kind']} | {i['expr']}" for i in items)
    vals = "\n".join(f"{t}: " + "; ".join(f"{k}={fmt(v, next(i['kind'] for i in items if i['key'] == k))}" for k, v in r.items() if v is not None)
                      for t, r in latest_vals.items())
    return ("METRIC AUDIT. You are an independent reviewer of a financial metric plan for these companies: " + ", ".join(tickers) + ".\n"
            "Every metric below is a formula over XBRL concepts, evaluated by code. Look for formulas that do not measure what their label says:\n"
            "1) Inside coalesce(...) an alternative that is a DIFFERENT measure from the label (for example a leverage ratio used as a fallback "
            "for CET1, or a reserve concept covering a different loan book). List it under drop_alternatives with the exact alternative text.\n"
            "2) A metric whose label and formula disagree, or whose computed values are implausible for that company's business "
            "(for example a CET1 ratio below 8% for a large bank, a margin above 100% that is not a ratio of loss, a negative expense). List it under "
            "drop_metrics. If only ONE company's value is wrong (a tag covering part of its business, a data gap) give that ticker in "
            "\"company\": the metric then stays for the others. A metric that is standard for this industry (provision, loan-to-deposit, "
            "allowance coverage, capital ratios for a bank) must never be dropped for every company because one company's value is off. A label that uses a standard finance term with a different meaning than the formula (for example 'operating leverage' for "
            "operating income / gross profit, or 'total shareholder return' for buybacks plus dividends) must be fixed under rename with an accurate "
            "label (for example 'Operating income % of gross profit', 'Shareholder payout (buybacks + dividends)'). Never blank or drop a value because it is negative, unusually high or low, or differs from 'typical ranges' or from the other company: "
            "real businesses differ (a reserve release gives a negative provision). Report a company's value as wrong ONLY when the tag "
            "measures something other than the label says (partial scope, different measure, wrong scale), and name the tag or reported "
            "figure that proves it. Keep renamed labels short (under 45 characters). Be conservative: only report what you are sure is wrong; return empty lists when the plan is sound.\n\n"
            f"PLAN\n{cur}\n\nCOMPUTED VALUES (latest period of each company)\n{vals}\n\n"
            'Reply with ONLY JSON: {"drop_alternatives": [{"key": "...", "alternative": "...", "why": "..."}], '
            '"drop_metrics": [{"key": "...", "company": "TICKER or omit", "why": "..."}], "rename": [{"key": "...", "label": "..."}]}\nJSON:')


class _DropAlt(ast.NodeTransformer):
    def __init__(self, alt: str):
        self.alt, self.hit = alt.replace(" ", ""), False

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "coalesce":
            keep = [a for a in node.args if ast.unparse(a).replace(" ", "") != self.alt]
            if len(keep) != len(node.args):
                self.hit = True
                node.args = keep
        return node


def audit_plan(items: list[dict], tickers: list[str], units: dict) -> tuple[list[dict], list[str]]:
    """Second AI pass: removes fallbacks that measure something else and metrics that look wrong. It can only remove, never add.
    -> (items, [what was removed and why])."""
    latest_vals = {}
    for t in tickers:
        for b in ("10-K", "10-Q"):
            df = _load(b, [t])
            if df:
                period = max(p for (tk, p) in df if tk == t)
                latest_vals[t] = _evaluate(items, df[(t, period)], b, prev=df.get((t, prev_year(period))), known=_known(df, t, period))
                break
    data = json.loads(re.search(r"\{.*\}", _ask(_audit_prompt(tickers, items, latest_vals)) or "", re.S).group(0))
    log_, raw = [], [{k: v for k, v in i.items() if k != "_ast"} for i in items]
    orig = {r["key"]: r["expr"] for r in raw}
    by_key = {r["key"]: r for r in raw}
    for d in (data.get("drop_alternatives") or [])[:20]:
        r = by_key.get(str((d or {}).get("key")))
        if not r:
            continue
        tr = _DropAlt(str(d.get("alternative", "")))
        try:
            new = tr.visit(_parse(r["expr"]))
        except FormulaError:
            continue
        if tr.hit:
            if not getattr(new, "args", [1]):
                by_key.pop(r["key"], None)
            else:
                r["expr"] = ast.unparse(new)
            log_.append(f"{r['key']}: dropped alternative {d.get('alternative')} ({str(d.get('why', ''))[:80]})")
    for d in (data.get("drop_metrics") or [])[:20]:
        k = str((d or {}).get("key"))
        co = str((d or {}).get("company") or "").strip().upper()
        if k in by_key and co in {t.upper() for t in tickers}:
            by_key[k]["skip"] = sorted(set(by_key[k].get("skip") or []) | {co})
            log_.append(f"{k}: shown as n/a for {co} only ({str(d.get('why', ''))[:80]})")
        elif k in by_key:
            by_key.pop(k)
            log_.append(f"{k}: removed ({str(d.get('why', ''))[:80]})")
    for d in (data.get("rename") or [])[:20]:
        r = by_key.get(str((d or {}).get("key")))
        lab = str((d or {}).get("label") or "").strip()[:80]
        if r and lab and lab != r["label"] and len(lab) <= 45 and "(multiple)" not in lab.lower():     # short, plain labels only
            log_.append(f"{r['key']}: renamed '{r['label']}' -> '{lab}'")
            r["label"] = lab
    kept = [r for r in raw if r["key"] in by_key]
    if len(kept) < max(5, int(len(raw) * 0.7)):          # a reviewer that wants to delete most of the plan is itself suspect
        return items, ["audit ignored: it would remove too much"]
    new_items, rej = validate(kept, units)
    if new_items:                                           # an alternative the reviewer dislikes may be the ONLY source for a company: code decides
        try:
            after = _latest_by_company(new_items, tickers)
            lost = {k for t, res in latest_vals.items() for k, v in res.items()
                    if v is not None and t in after and after[t][1].get(k) is None and k in by_key and by_key[k]["expr"] != orig.get(k)}
            if lost:
                for r in kept:
                    if r["key"] in lost:
                        log_.append(f"{r['key']}: audit change undone (a company would lose its value)")
                        r["expr"] = orig[r["key"]]
                new_items, rej = validate(kept, units)
        except Exception as e:
            log.warning("audit coverage check skipped: %s", e)
    return (new_items, log_ + [f"{k}: removed after the audit ({why})" for k, why in rej]) if new_items else (items, [])


def checklist_repair(items: list[dict], tickers: list[str], cat: dict, units: dict) -> tuple[list[dict], list[str]]:
    """One AI round that asks what analysts of THIS industry always check and the plan lacks (return on equity, EPS, capital ratios ...).
    New lines are kept only when they validate and compute for at least one company; at most 8 are added."""
    cur = "\n".join(f"{i['key']} | {i['label']} | kind={i['kind']} | {i['expr']}" for i in items)
    prompt = ("CHECKLIST REPAIR. Below is a metric plan for " + ", ".join(tickers) + ". Think of the standard measures an analyst covering this "
              "industry always checks (returns on equity and on tangible equity, EPS, margins, capital and funding ratios, credit quality, "
              "unit economics, whatever is standard for this kind of business; no cash-flow lines for banks, insurers or brokers). List those that are MISSING from the plan, most important "
              "first, at most 8, each as a full item in the same format as the plan, using ONLY concept names that appear in the data below. "
              "Return an empty list when the plan already covers them.\n\n" + _RULES + f"\nPLAN\n{cur}\n\n"
              f"COMPANIES AND THEIR AVAILABLE DATA\n{_catalog_text(tickers, cat)}\n\n"
              'Reply with ONLY JSON: {"items": [{"key": "...", "label": "...", "expr": "...", "kind": "pct", "direction": 1, "area": "...", '
              '"tier": 1, "chart": false, "valuation": false, "growth": false, "growth_direction": 0, "headline": false, "summary": false}]}\nJSON:')
    new = [x for x in _parse_items(_ask(prompt)) if isinstance(x, dict)][:8]
    have = {i["label"].strip().lower() for i in items} | {i["key"] for i in items}
    raw = [{k: v for k, v in i.items() if k != "_ast"} for i in items]
    add = [x for x in new if str(x.get("label", "")).strip().lower() not in have and str(x.get("key", "")) not in have]
    if not add:
        return items, []
    merged, rej = validate(raw + add, units)
    fresh = [i for i in merged if i["key"] not in {r["key"] for r in raw}]
    if not fresh:
        return items, []
    cov = _coverage(merged, tickers)
    ok = [i for i in fresh if any(i["key"] in c["ok"] for c in cov.values())]
    keep = {i["key"] for i in ok}
    final = [i for i in merged if i["key"] in keep or i["key"] in {r["key"] for r in raw}]
    return final, [f"{i['key']}: added to the plan ({i['label']})" for i in ok]


def _latest_by_company(items: list[dict], tickers: list[str]) -> dict:
    """{ticker: (raw concept values, computed items)} for each company's latest annual (else quarterly) period."""
    out = {}
    for t in tickers:
        for b in ("10-K", "10-Q"):
            df = _load(b, [t])
            if df:
                period = max((p for (tk, p) in df if tk == t), key=_sort_key)
                vals = df[(t, period)]
                out[t] = (vals, _evaluate(items, vals, b, prev=df.get((t, prev_year(period))), known=_known(df, t, period)))
                break
    return out


SCALE_GAP = 6.0


def _conflicts(items: list[dict], latest: dict) -> list[str]:
    """Keys of ratio lines whose latest values differ by more than SCALE_GAP times between companies: usually one company's tag
    covers only part of the business (a 4.9B 'loans' line next to 501B of deposits), not a real difference."""
    bad = []
    for it in items:
        if it["kind"] not in ("pct", "x"):
            continue
        allv = [r[1].get(it["key"]) for r in latest.values()]
        v = [x for x in allv if x is not None and x > 0]
        if len(v) >= 2 and max(v) / min(v) > SCALE_GAP:
            bad.append(it["key"])
        elif v and len(allv) >= 2 and any(x is None for x in allv) and it["tier"] <= 2 and not it.get("valuation"):
            bad.append(it["key"])                         # one company has it and another does not: often a tag the second one files differently
    return bad


def _closure(items: list[dict], keys: list[str]) -> list[dict]:
    by = {i["key"]: i for i in items}
    seen, todo = [], list(keys)
    while todo:
        k = todo.pop()
        if k in by and k not in seen:
            seen.append(k)
            todo += [n for n in _names(by[k]["_ast"]) if n in by]
    return [by[k] for k in seen]


def _coalesce_nodes(tree) -> list:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "coalesce" and len(n.args) >= 2]


def _propagate(raw: list[dict], old: dict[str, str]) -> list[str]:
    """When a fix changed the alternatives of a coalesce(...), every OTHER formula listing exactly the same alternatives (the total-loans
    line behind a loan-to-deposit ratio) gets the same change, so related lines never disagree."""
    notes = []
    for r in raw:
        before = old.get(r["key"])
        if before is None or before == r["expr"]:
            continue
        try:
            o_nodes, n_nodes = _coalesce_nodes(_parse(before)), _coalesce_nodes(_parse(r["expr"]))
        except FormulaError:
            continue
        if len(o_nodes) != len(n_nodes):
            continue
        for on, nn in zip(o_nodes, n_nodes):
            ot, nt = [ast.unparse(a) for a in on.args], [ast.unparse(a) for a in nn.args]
            if ot == nt:
                continue
            for r2 in raw:
                if r2 is r or r2["expr"] != old.get(r2["key"], r2["expr"]):
                    continue                                              # leave formulas the fix already touched
                try:
                    t2 = _parse(r2["expr"])
                except FormulaError:
                    continue
                hit = False
                for n2 in _coalesce_nodes(t2):
                    if [ast.unparse(a) for a in n2.args] == ot:
                        n2.args = [ast.parse(x, mode="eval").body for x in nt]
                        hit = True
                if hit:
                    r2["expr"] = ast.unparse(t2)
                    notes.append(f"{r2['key']}: same tag change as {r['key']}")
    return notes


def _set_first(expr: str, argset: frozenset, first: str) -> str | None:
    """The formula with `first` moved to the front of every coalesce(...) whose alternatives are exactly `argset`; None if nothing changes."""
    try:
        tree = _parse(expr)
    except FormulaError:
        return None
    changed = False
    for n in _coalesce_nodes(tree):
        texts = [ast.unparse(a) for a in n.args]
        if frozenset(texts) == argset and texts[0] != first and first in texts and not isinstance(n.args[texts.index(first)], ast.Constant):
            j = texts.index(first)
            n.args = [n.args[j]] + n.args[:j] + n.args[j + 1:]
            changed = True
    return ast.unparse(tree) if changed else None


def reorder_search(items: list[dict], tickers: list[str], units: dict, bad: list[str]) -> tuple[list[dict], list[str]]:
    """Code-only repair: try each alternative as the FIRST choice of the coalesce(...) lists behind the conflicting ratios (and of every
    other formula that lists the same alternatives), and keep the ordering that removes the most cross-company disagreement."""
    raw = [{k: v for k, v in i.items() if k != "_ast"} for i in items]
    cands = []
    for it in _closure(items, bad):
        for n in _coalesce_nodes(_parse(it["expr"])):
            texts = [ast.unparse(a) for a in n.args]
            for t in texts[1:]:
                cands.append((frozenset(texts), t))
    best_items, best_raw, best_n, notes = items, raw, len(bad), []
    for argset, first in dict.fromkeys(cands):
        trial = []
        for r in best_raw:
            e = _set_first(r["expr"], argset, first)
            trial.append({**r, "expr": e} if e else r)
        if trial == best_raw:
            continue
        new_items, _rej = validate(trial, units)
        if len(new_items) < len(items):
            continue
        n = len(_conflicts(new_items, _latest_by_company(new_items, tickers)))
        if n < best_n:
            best_items, best_raw, best_n = new_items, trial, n
            notes.append(f"reordered {', '.join(sorted(argset))[:100]} so {first} comes first ({n} disagreement(s) left)")
    return best_items, notes


def value_audit(items: list[dict], tickers: list[str], units: dict) -> tuple[list[dict], list[str]]:
    """Checks the numbers: ratios that differ wildly between companies are repaired by the AI (it sees the raw tag values) and, when
    that does not help, by a code search over the ordering of the alternative tags. Always keeps the original if nothing improves."""
    if len(tickers) < 2:
        return items, []
    bad = _conflicts(items, _latest_by_company(items, tickers))
    if not bad:
        return items, []
    notes: list[str] = []
    try:
        new, n1 = _value_audit_ai(items, tickers, units)
        notes += n1
        if new is not items and len(_conflicts(new, _latest_by_company(new, tickers))) < len(bad):
            return new, notes
    except Exception as e:
        notes.append(f"value audit by the AI skipped ({str(e)[:80]})")
    new, n2 = reorder_search(items, tickers, units, bad)
    return new, notes + n2


def _fit_candidates(items: list[dict], bad: list[str], latest: dict) -> str:
    """For each conflicting ratio A / B: the tags of each company whose value would make its ratio match the other companies'
    (found by code from the numbers), so the AI can pick the whole-business tag instead of guessing names."""
    by = {i["key"]: i for i in items}
    lines = []
    for key in bad:
        node = by[key]["_ast"]
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
            continue
        used = _names(node)
        for t, (vals, res) in latest.items():
            others = sorted(r[1].get(key) for tt, r in latest.items() if tt != t and r[1].get(key) not in (None, 0))
            if not others:
                continue
            env = {c: (v, _UNIT.get(u, {}), fl) for c, (v, u, fl) in vals.items()}
            for i in items:
                env[i["key"]] = (res.get(i["key"]), _KIND_UNIT[i["kind"]], 0)
            try:
                den = _ev(node.right, env)[0]
                _, unit, tm = _ev(node.left, env)
            except FormulaError:
                continue
            own = res.get(key)
            med = others[len(others) // 2]
            if own is not None and own > 0 and 1 / 3 <= own / med <= 3:
                continue                                                  # this company's value is in line with the others'
            frac = med / (100.0 if by[key]["kind"] == "pct" else 1.0)
            if not den or den <= 0 or frac <= 0:
                continue
            exp = frac * den
            near = sorted(((abs(math.log(v / exp)), n, v) for n, (v, u, fl) in vals.items()
                           if n not in used and v > 0 and _UNIT.get(u, {}) == unit and (tm is None or fl == tm) and 0.35 * exp <= v <= 3 * exp))[:8]
            if near:
                lines.append(f"{t}, for {key}: a numerator near {exp:.6g} would match the others; tags with similar values: " +
                             ", ".join(f"{n}={v:.6g}" for _, n, v in near))
    return "\n".join(lines)


def _value_audit_ai(items: list[dict], tickers: list[str], units: dict) -> tuple[list[dict], list[str]]:
    """Third AI pass, on the NUMBERS: when a ratio differs wildly between companies, the AI sees each company's raw tag values and
    rewrites the formulas (reorder the tags, pick the tag that covers the whole business). Code keeps the rewrite only if the
    disagreement shrinks; otherwise the original plan stays. -> (items, notes)."""
    if len(tickers) < 2:
        return items, []
    latest = _latest_by_company(items, tickers)
    bad = _conflicts(items, latest)
    if not bad:
        return items, []
    rel = _closure(items, bad)
    names = sorted({n for i in rel for n in _names(i["_ast"]) if n in units})
    lines = []
    for t, (vals, res) in latest.items():
        lines.append(f"{t}: results " + ", ".join(f"{i['key']}={res.get(i['key'])}" for i in rel) + "\n    tags " +
                     ", ".join(f"{n}={vals[n][0]:.6g}" for n in names if n in vals))
    prompt = ("VALUE AUDIT. A financial-statement ratio below differs by more than 6 times between companies in the same industry, which "
              "usually means one company's tag covers only part of the business (a sub-portfolio, a segment, a single line) while another's "
              "covers the whole. Below are the formulas and each company's latest raw tag values and results (amounts in US$ millions). "
              "Rewrite the formulas so every company's figure measures the SAME whole-business quantity: reorder coalesce(...) so the "
              "tag that covers the whole business comes first, or drop a tag that covers only a part. Use ONLY tags listed. If the "
              "difference is genuine, return no fixes.\n"
              "FORMULAS:\n" + "\n".join(f"{i['key']} ({i['label']}): {i['expr']}" for i in rel) + "\nVALUES:\n" + "\n".join(lines) +
              "\nOTHER TAGS THAT WOULD FIT (found by code from the numbers; any of them may be the whole-business tag, or none):\n" +
              (_fit_candidates(items, bad, latest) or "(none)") +
              '\n\nReturn ONLY JSON: {"fixes": [{"key": "...", "expr": "the full new formula", "why": "short"}]}')
    m = re.search(r"\{.*\}", _ask(prompt) or "", re.S)
    data = json.loads(m.group(0)) if m else {}
    raw = [{k: v for k, v in i.items() if k != "_ast"} for i in items]
    by, notes = {r["key"]: r for r in raw}, []
    orig = {r["key"]: r["expr"] for r in raw}
    for d in (data.get("fixes") or [])[:10]:
        r = by.get(str((d or {}).get("key")))
        if r and str(d.get("expr") or "").strip() and str(d["expr"]).strip() != r["expr"]:
            notes.append(f"{r['key']}: {r['expr'][:60]} -> {str(d['expr'])[:80]} ({str(d.get('why', ''))[:60]})")
            r["expr"] = str(d["expr"]).strip()
    if not notes:
        return items, []
    notes += _propagate(raw, orig)
    new_items, _rej = validate(raw, units)
    if len(new_items) < len(items):
        return items, ["value audit ignored: its rewrite broke other formulas"]
    new_bad = _conflicts(new_items, _latest_by_company(new_items, tickers))
    if len(new_bad) < len(bad):
        return new_items, notes
    return items, ["value audit ignored: the rewrite did not reduce the disagreement"]



def edit_plan(tickers: list[str], key: str, expr: str | None = None, label: str | None = None) -> str:
    """Change one metric of the STORED plan without calling the AI (python metrics.py JPM GS --set key="formula").
    The new formula is validated like any other; an invalid one is refused and nothing is saved."""
    tickers = sorted({t.upper() for t in tickers})
    scope = _scope(tickers)
    _init()
    _cat, units = _catalog(tickers)
    with model.db() as c:
        r = c.execute("SELECT plan, source FROM metric_plans WHERE scope=?", (scope,)).fetchone()
    if not r:
        return "no stored plan for these companies: generate a report (or --replan) first"
    data = json.loads(r["plan"])
    items = data["items"]
    it = next((i for i in items if i["key"] == key), None)
    if it is None:
        near = [i["key"] for i in items if any(w in i["key"] for w in key.lower().split("_"))][:8]
        return f"unknown key '{key}'. Similar keys: {', '.join(near) or 'none'}"
    if expr:
        it["expr"] = expr.strip()
    if label:
        it["label"] = label.strip()[:80]
    ok, rej = validate(items, units)
    bad = [why for k, why in rej if k == key]
    if bad or not any(i["key"] == key for i in ok):
        return f"refused: {bad[0] if bad else 'the formula does not validate'}; nothing was saved"
    slim = [{k: v for k, v in i.items() if k != "_ast"} for i in ok]
    data.update({"version": max(int(data.get("version") or 0), PLAN_VERSION), "items": slim})
    with model.db() as c:
        c.execute("INSERT OR REPLACE INTO metric_plans(scope, plan, made, source) VALUES (?,?,?,?)",
                  (scope, json.dumps(data), str(time.time()), r["source"]))
    _PLANS.pop(scope, None)
    return f"saved {key}: {next(i for i in ok if i['key'] == key)['expr']}"


def drop_from_plan(tickers: list[str], key: str) -> str:
    """Remove one metric (and any metric that is built from it) from the STORED plan, without calling the AI."""
    tickers = sorted({t.upper() for t in tickers})
    scope = _scope(tickers)
    _init()
    _cat, units = _catalog(tickers)
    with model.db() as c:
        r = c.execute("SELECT plan, source FROM metric_plans WHERE scope=?", (scope,)).fetchone()
    if not r:
        return "no stored plan for these companies"
    data = json.loads(r["plan"])
    if not any(i["key"] == key for i in data["items"]):
        return f"unknown key '{key}'"
    ok, _rej = validate([i for i in data["items"] if i["key"] != key], units)       # dependants fail validation and go too
    gone = [i["key"] for i in data["items"] if i["key"] not in {o["key"] for o in ok}]
    data["items"] = [{k: v for k, v in i.items() if k != "_ast"} for i in ok]
    with model.db() as c:
        c.execute("INSERT OR REPLACE INTO metric_plans(scope, plan, made, source) VALUES (?,?,?,?)",
                  (scope, json.dumps(data), str(time.time()), r["source"]))
    _PLANS.pop(scope, None)
    return "removed: " + ", ".join(gone)


def replan(tickers: list[str]) -> dict:
    """Forget the stored plan for these companies and let the AI plan again."""
    _PLANS.pop(_scope(tickers), None)
    return plan_for(tickers, force=True)


def definitions(tickers: list[str]) -> list[tuple[str, str, str, str]]:
    """[(label, formula, area, inputs used)] - how every metric is calculated, for the audit appendix. 'Inputs used' shows the
    XBRL tag each company's data actually fed into a coalesce(...) formula, and is filled only when the companies differ."""
    items = plan_for(tickers)["items"]
    used: dict[str, dict[str, str]] = {}
    for t in sorted({x.upper() for x in tickers}):
        for b in ("10-K", "10-Q"):
            try:                                              # the "inputs used" column is a bonus: its failure must never remove the appendix
                data = _load(b, [t])
                periods = [p for (tk, p) in data if tk == t]
                if periods:
                    trace: dict = {}
                    last = max(periods, key=_sort_key)
                    _evaluate(items, data[(t, last)], b, trace, prev=data.get((t, prev_year(last))), known=_known(data, t, last))
                    for k, v in trace.items():
                        used.setdefault(k, {})[t] = v
                    break
            except Exception as e:
                log.warning("appendix inputs skipped for %s %s: %s", t, b, e)
    out = []
    for i in items:
        u = used.get(i["key"], {})
        note = "; ".join(f"{t}: {v}" for t, v in u.items()) if len(set(u.values())) > 1 else ""
        out.append((i["label"], i["expr"], i["area"] + (" (detail)" if i.get("tier") == 3 else ""), note))
    return out


def plan_note(tickers: list[str]) -> str:
    return plan_for(tickers).get("note", "")


# ════════════════════════════════════════════════════════════════════
# 4. REGISTRIES (filled from the plan; the report and chart code read these)
# ════════════════════════════════════════════════════════════════════
LABELS: dict[str, str] = {}
KINDS: dict[str, str] = {}
DIRECTION: dict[str, int] = {}
METRICS: dict[str, tuple] = {}          # key -> (label, kind, direction, area, None)
AREA_ORDER: list[str] = ["Growth"]
HEADLINE: list[str] = []
SUMMARY: list[str] = []
SHOWN_GROWTH: set[str] = set()          # growth rows worth showing: tier-1 lines and rated tier-2 lines
TIER: dict[str, int] = {}              # key -> 1 core | 2 supporting | 3 detail
VALUATION: list[str] = []              # keys shown in the valuation and share-trend section
CHART: list[str] = []                  # keys the AI wants plotted, most important first (pct -> panels, money -> bars)


MAX_CORE, MAX_SHOWN, MAX_GROWTH_ROWS = 14, 28, 6


def _cap_tiers(items: list[dict]) -> None:
    """Keeps the report tables readable whatever the AI proposed: at most MAX_CORE core lines and MAX_SHOWN core + supporting lines;
    the surplus (latest in plan order, never a headline or chart pick) moves down a tier."""
    core = [i for i in items if i["tier"] == 1]
    for i in [i for i in core if not i["headline"] and not i["chart"]][::-1] + [i for i in core if not i["headline"] and i["chart"]][::-1]:
        if sum(1 for x in items if x["tier"] == 1) <= MAX_CORE:
            break
        i["tier"] = 2
    for i in [i for i in items if i["tier"] == 2 and not i["chart"]][::-1] + [i for i in items if i["tier"] == 2][::-1]:
        if sum(1 for x in items if x["tier"] <= 2) <= MAX_SHOWN:
            break
        i["tier"] = 3


def _register(items: list[dict]) -> None:
    _cap_tiers(items)
    head, summ = [], []
    TIER.clear()
    SHOWN_GROWTH.clear()
    CHART[:] = [i["key"] for i in items if i.get("chart")]
    VALUATION[:] = [i["key"] for i in items if i.get("valuation")]
    for it in items:
        k = it["key"]
        TIER[k] = it.get("tier", 2)
        LABELS[k], KINDS[k], DIRECTION[k] = it["label"], it["kind"], it["direction"]
        METRICS[k] = (it["label"], it["kind"], it["direction"], it["area"], None)
        if it["area"] not in AREA_ORDER:
            AREA_ORDER.append(it["area"])
        if it["headline"]:
            head.append(k)
        if it["summary"]:
            summ.append(k)
        if it["growth"]:
            g, q = f"{k}_growth", f"{k}_qoq"
            LABELS[g], KINDS[g], DIRECTION[g] = f"{it['label']} growth (YoY)", "pct", it["growth_direction"]
            METRICS[g] = (LABELS[g], "pct", it["growth_direction"], "Growth", None)
            TIER[g] = TIER[q] = 1 if TIER[k] == 1 else 3
            if TIER[k] == 1 and len([x for x in SHOWN_GROWTH if x.endswith("_growth")]) < MAX_GROWTH_ROWS:
                SHOWN_GROWTH.add(g)
                SHOWN_GROWTH.add(q)
            LABELS[q], KINDS[q], DIRECTION[q] = f"{it['label']} growth vs previous quarter", "pct", 0
            METRICS[q] = (LABELS[q], "pct", 0, "Growth", None)
    HEADLINE[:] = head or [i["key"] for i in items[:6]]
    SUMMARY[:] = summ or HEADLINE[:3]


# ════════════════════════════════════════════════════════════════════
# 5. LOADING: facts -> one wide table (ticker, period) x (metrics)
# ════════════════════════════════════════════════════════════════════
def _sort_key(period: str):
    return (int(period[2:]), 0) if period.startswith("FY") else (int(period[:4]), int(period[5:7]))


def prev_year(period: str) -> str:
    return f"FY{int(period[2:]) - 1}" if period.startswith("FY") else f"{int(period[:4]) - 1}-{period[5:7]}"


def _load(basis: str, tickers: list[str] | None) -> dict:
    """{(ticker, period): {concept: (value, unit, flow)}} - verified facts only; the filing's own period beats a comparative; newest wins."""
    _init()
    sql = ("SELECT f.ticker, f.filing_date, x.concept, x.unit, x.period, x.value, x.is_prior, x.flow FROM facts x JOIN filings f ON f.id=x.filing_id "
           "WHERE f.form_type=? AND (x.verified IS NULL OR x.verified=1)")
    params: list = [basis]
    if tickers:
        sql += f" AND f.ticker IN ({','.join('?' * len(tickers))})"
        params += [t.upper() for t in tickers]
    with model.db() as c:
        rows = [tuple(r) for r in c.execute(sql, params).fetchall()]
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["ticker", "filed", "concept", "unit", "period", "value", "prior", "flow"])
    df = df.sort_values(["prior", "filed"], ascending=[True, False]).drop_duplicates(["ticker", "concept", "period"])
    out: dict = {}
    for r in df.itertuples(index=False):
        out.setdefault((r.ticker, r.period), {})[r.concept] = (float(r.value), r.unit or "USD", int(r.flow or 0))
    return out


def _fy_end_months(tickers: list[str] | None) -> dict:
    """{ticker: (latest fiscal year, calendar year of its end, 'MM' of its end)} from the stored 10-K filings."""
    sql = "SELECT ticker, fiscal_year, period_end FROM filings WHERE form_type='10-K' AND period_end IS NOT NULL"
    with model.db() as c:
        rows = [tuple(r) for r in c.execute(sql).fetchall()]
    out: dict = {}
    for t, fy, pe in rows:
        if tickers and t not in [x.upper() for x in tickers]:
            continue
        try:
            cand = (int(fy) if fy else int(pe[:4]), int(pe[:4]), pe[5:7])
        except (TypeError, ValueError):
            continue
        if t not in out or cand[1:] > out[t][1:]:
            out[t] = cand
    return out


def table(basis: str = "10-K", tickers: list[str] | None = None) -> pd.DataFrame:
    """Rows = (ticker, period); columns = the AI-planned metrics plus growth. Empty DataFrame when nothing is stored."""
    with model.db() as c:
        c.execute(_DDL)
    if not tickers:
        with model.db() as c:
            tickers = [r[0] for r in c.execute("SELECT DISTINCT ticker FROM facts_done d JOIN filings f ON f.id=d.filing_id").fetchall()]
    data = _load(basis, tickers)
    if not data:
        return pd.DataFrame()
    if basis == "10-Q":                                       # a fiscal year-end balance is one number: the audited 10-K one
        ends = _fy_end_months(tickers)
        for (t, fy), ann in _load("10-K", tickers).items():
            ref = ends.get(t)
            if not ref or not fy.startswith("FY"):
                continue
            key = (t, f"{ref[1] - (ref[0] - int(fy[2:]))}-{ref[2]}")
            if key in data:
                data[key] = {**data[key], **{c: v for c, v in ann.items() if v[2] == 0}}
    plan = plan_for(tickers)
    items = plan["items"]
    if not items:
        return pd.DataFrame()
    _register(items)
    recs = []
    pins = {t: _pin_map(items, data, t) for t in {k[0] for k in data}}
    for (t, p), vals in data.items():
        row = {"ticker": t, "period": p}
        row.update(_evaluate(items, vals, basis, prev=data.get((t, prev_year(p))), known=_known(data, t, p), pin=pins[t]))
        for it in items:
            if t in (it.get("skip") or []):
                row[it["key"]] = None                         # the audit found this company's value wrong: n/a, not a wrong number
        recs.append(row)
    wide = pd.DataFrame(recs)
    wide["_k"] = wide["period"].map(_sort_key)
    wide = wide.sort_values(["ticker", "_k"]).reset_index(drop=True)
    idx = {(r.ticker, r.period): i for i, r in enumerate(wide.itertuples())}

    def change(new, old):
        return None if new is None or old is None or pd.isna(new) or pd.isna(old) or old <= 0 or new < 0 else (new - old) / old * 100.0   # n/m unless both are positive

    for it in items:
        if not it["growth"]:
            continue
        b = it["key"]
        yoy, qoq = [], []
        for r in wide.itertuples():
            j = idx.get((r.ticker, prev_year(r.period)))
            yoy.append(change(getattr(r, b, None), wide.at[j, b] if j is not None else None))
            if basis == "10-Q":
                y, m = int(r.period[:4]), int(r.period[5:7]) - 3
                if m <= 0:
                    y, m = y - 1, m + 12
                j = idx.get((r.ticker, f"{y}-{m:02d}"))
                qoq.append(change(getattr(r, b, None), wide.at[j, b] if j is not None else None))
        wide[f"{b}_growth"] = yoy
        if basis == "10-Q":
            wide[f"{b}_qoq"] = qoq
    wide = wide.drop(columns="_k")
    wide.attrs["plan"] = plan
    return wide


def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "n/a"
    if kind == "pct":
        if abs(v) >= 1000:                                  # a ratio against a near-zero base carries no information
            return ">1,000%" if v > 0 else "<-1,000%"
        return f"{v:.1f}%"
    if kind == "x":
        return f"{v:.2f}x"
    if kind == "days":
        return f"{v:,.0f} days"
    if kind == "eps":
        return f"{'-' if v < 0 else ''}${abs(v):,.2f}"
    if kind == "count":
        return f"{v / 1000:,.2f}B sh" if abs(v) >= 1000 else f"{v:,.1f}M sh"
    sign = "-" if v < 0 else ""
    a = abs(v)                                              # money is US$ millions; small companies need K / $
    if a >= 1000:
        return f"{sign}${a / 1000:,.2f}B"
    if a >= 1:
        return f"{sign}${a:,.0f}M"
    if a >= 0.001:
        return f"{sign}${a * 1000:,.0f}K"
    return f"{sign}${a * 1e6:,.0f}"


def _fold_growth_keys(items):
    """A plan line named X_growth / X_qoq collides with the automatic growth columns. Fold it into X's growth flag. -> (items, [(key, reason)])"""
    items = [dict(i) if isinstance(i, dict) else i for i in (items or [])]
    by = {str(i.get("key")): i for i in items if isinstance(i, dict)}
    out, notes = [], []
    for it in items:
        key = str(it.get("key", "")) if isinstance(it, dict) else ""
        suf = next((s for s in ("_growth", "_qoq") if key.endswith(s)), None)
        if not suf:
            out.append(it)
            continue
        base = by.get(key[: -len(suf)])
        if base is not None and base is not it:
            base["growth"] = True
            if not base.get("growth_direction"):
                base["growth_direction"] = it.get("growth_direction", 0)
            notes.append((key, f"reserved name: folded into growth=true on {key[:-len(suf)]}"))
        else:
            notes.append((key, "reserved name (_growth/_qoq) with no base line: skipped"))
    return out, notes


def prev_quarter(period: str) -> str:
    """'2026-10' -> '2026-07'; '2026-01' -> '2025-10' (periods are labelled by the period-end month)."""
    y, m = int(period[:4]), int(period[5:7])
    m -= 3
    if m < 1:
        m, y = m + 12, y - 1
    return f"{y}-{m:02d}"


def _is_growth_key(k: str) -> bool:
    return k.endswith("_growth") or k.endswith("_qoq")


def resolve_metric(text: str) -> str | None:
    """Free text ('operating income', 'op margin') -> plan key. Exact key, exact label, then word overlap. Call after table()."""
    t = (text or "").strip().lower().replace("_", " ")
    if not t:
        return None
    keys = [k for k in LABELS if not _is_growth_key(k)]
    for k in keys:
        if k.replace("_", " ") == t or LABELS[k].lower() == t:
            return k
    words = set(re.findall(r"[a-z0-9]+", t)) - {"the", "of", "a", "in", "for"}
    best, score = None, 0.0
    for k in keys:
        w = set(re.findall(r"[a-z0-9]+", (LABELS[k] + " " + k.replace("_", " ")).lower())) - {"the", "of", "a", "in", "for"}
        if not w or not words:
            continue
        s = len(words & w) / len(words | w)
        if s > score:
            best, score = k, s
    return best if score >= 0.5 else None


def _delta(new, old, kind: str) -> dict:
    """Change between two values of one metric. Percent kinds change in points; levels in percent (n/m when the base is not positive)."""
    if new is None or old is None or pd.isna(new) or pd.isna(old):
        return {"abs": None, "pct": None, "text": "n/a"}
    d = float(new) - float(old)
    if kind in ("pct", "x", "days"):
        unit = {"pct": " pts", "x": "x", "days": " days"}[kind]
        return {"abs": d, "pct": None, "text": f"{d:+,.2f}{unit}"}
    if old > 0 and new >= 0:
        p = d / float(old) * 100
        return {"abs": d, "pct": p, "text": f"{p:+.1f}% ({'+' if d >= 0 else '-'}{fmt(abs(d), kind)})"}
    return {"abs": d, "pct": None, "text": "n/m (base not positive)"}


def metric_change(ticker: str, key: str, basis: str = "10-Q", period: str | None = None, df=None) -> dict:
    """Code-only: one metric at a period vs the previous quarter (10-Q) and the same period a year earlier.
    Reads the base column only (never the growth columns). Returns {"error": ...} when the data is missing."""
    t = ticker.upper()
    df = table(basis, [t]) if df is None else df
    if df is None or df.empty:
        return {"error": f"no {basis} data stored for {t}"}
    if key not in df.columns or _is_growth_key(key):
        return {"error": f"metric {key} is not available for {t}"}
    rows = df[df["ticker"] == t].set_index("period")
    if rows.empty:
        return {"error": f"no {basis} periods for {t}"}
    per = period or sorted(rows.index, key=_sort_key)[-1]
    if per not in rows.index or pd.isna(rows.loc[per, key]):
        return {"error": f"{key} has no value for {t} {per}"}
    kind, label = KINDS.get(key, "money"), LABELS.get(key, key)
    val = float(rows.loc[per, key])
    comps = []
    for name, other in (([("previous quarter", prev_quarter(per))] if basis == "10-Q" else []) + [("year earlier", prev_year(per))]):
        ov = rows.loc[other, key] if other in rows.index else None
        comps.append({"vs": name, "period": other, "value": None if ov is None or pd.isna(ov) else float(ov),
                      "text": fmt(ov, kind), **_delta(val, ov, kind)})
    ctx = []
    if kind == "money" and "revenue" in rows.columns and key != "revenue":
        for name, p in [("now", per)] + [(c["vs"], c["period"]) for c in comps]:
            if p in rows.index and rows.loc[p, "revenue"] and not pd.isna(rows.loc[p, "revenue"]) and not pd.isna(rows.loc[p, key]):
                ctx.append({"when": name, "period": p, "label": f"{label} as % of revenue",
                            "text": f"{rows.loc[p, key] / rows.loc[p, 'revenue'] * 100:.1f}%"})
    return {"ticker": t, "key": key, "label": label, "kind": kind, "basis": basis, "period": per,
            "value": val, "text": fmt(val, kind), "comparisons": comps, "context": ctx}


def available(df: pd.DataFrame, tickers: list[str] | None = None) -> list[str]:
    """Metrics that at least one of the companies actually has - the only ones ever shown (no empty rows)."""
    sub = df if not tickers else df[df["ticker"].isin([t.upper() for t in tickers])]
    return [c for c in LABELS if c in sub.columns and sub[c].notna().any()]


def latest(df: pd.DataFrame, ticker: str) -> dict | None:
    sub = df[df["ticker"] == ticker.upper()]
    if sub.empty:
        return None
    return sub.iloc[-1].to_dict()


# ════════════════════════════════════════════════════════════════════
# 6. INDUSTRY, PEERS AND FISCAL YEAR
# ════════════════════════════════════════════════════════════════════
def industry(ticker: str) -> dict:
    p = facts.profile(ticker)
    return {"sic": p.get("sic") or "", "desc": p.get("sic_desc") or "", "fye": p.get("fye") or ""}


def _division(sic: str) -> str:
    """The SEC's own SIC division letter (A-J) from the first two digits of the code."""
    try:
        g = int(sic[:2])
    except ValueError:
        return ""
    for hi, d in ((9, "A"), (14, "B"), (17, "C"), (39, "D"), (49, "E"), (51, "F"), (59, "G"), (67, "H"), (89, "I"), (99, "J")):
        if g <= hi:
            return d
    return ""


def peers_for(ticker: str, pool: list[str] | None = None) -> list[str]:
    """Other stored companies in the same SEC industry (4-digit SIC, else the same 2-digit major group)."""
    me = industry(ticker)["sic"]
    if not me:
        return []
    pool = pool or [t for t in model_tickers() if t != ticker.upper()]
    same = [t for t in pool if t != ticker.upper() and industry(t)["sic"] == me]
    return same or [t for t in pool if t != ticker.upper() and industry(t)["sic"][:2] == me[:2] and industry(t)["sic"]]


def model_tickers() -> list[str]:
    with model.db() as c:
        return [r[0] for r in c.execute("SELECT DISTINCT ticker FROM facts_done d JOIN filings f ON f.id=d.filing_id").fetchall()]


def mixed_note(tickers: list[str]) -> str:
    """A warning when the companies are in different SEC industry divisions (their ratios are not like-for-like)."""
    groups = {t: _division(industry(t)["sic"]) for t in tickers if industry(t)["sic"]}
    if len(set(groups.values())) > 1:
        names = "; ".join(f"{t}: {industry(t)['desc'] or industry(t)['sic']}" for t in groups)
        return f"These companies are in different industries ({names}), so margins and ratios are not like-for-like."
    return ""


def aligned_year(ticker: str, period: str) -> str:
    """Label for charts that put companies side by side: a fiscal year that ends in January/February is mostly the previous calendar year."""
    if not period.startswith("FY"):
        return period
    fye = industry(ticker)["fye"]
    month = int(fye[:2]) if fye[:2].isdigit() else 12
    return f"FY{int(period[2:]) - 1}" if month <= 2 else period


# ════════════════════════════════════════════════════════════════════
# 7. SCORECARD AND PEER TABLE
# ════════════════════════════════════════════════════════════════════
_SCORE = {"strong": 1, "average": 0, "weak": -1, "improving": 1, "stable": 0, "declining": -1}


def _trend(new, old, kind, direction):
    if new is None or old is None or pd.isna(new) or pd.isna(old):
        return None
    if kind == "pct":
        delta, step = new - old, 0.5                        # percentage points
    else:
        delta, step = ((new - old) / abs(old) * 100.0 if old else 0.0), 2.0     # percent
    if direction < 0:
        delta = -delta
    return "improving" if delta > step else "declining" if delta < -step else "stable"


def scorecard(df: pd.DataFrame, ticker: str, cohort: list[str] | None = None) -> dict:
    """{area: {rating, score, items:[{key,label,value,rating,basis,detail}]}} for the company's latest period.
    Rating basis: rank among `cohort` (peers) when at least 3 companies have the metric, else the company's own change vs last year."""
    t = ticker.upper()
    sub = df[df["ticker"] == t]
    if sub.empty:
        return {}
    cur = sub.iloc[-1]
    prev = sub[sub["period"] == prev_year(cur["period"])]
    prev = prev.iloc[-1] if not prev.empty else None
    cohort = [c.upper() for c in (cohort or [])] or [t]
    if t not in cohort:
        cohort = cohort + [t]
    latest_rows = {c: df[df["ticker"] == c].iloc[-1] for c in cohort if not df[df["ticker"] == c].empty}
    areas: dict[str, list] = {}
    for key, (label, kind, direction, area, _fn) in METRICS.items():
        if direction == 0 or key not in df.columns or key in VALUATION or TIER.get(key, 2) > 2 or (key.endswith(("_growth", "_qoq")) and key not in SHOWN_GROWTH):
            continue
        v = cur.get(key)
        if v is None or pd.isna(v):
            continue
        values = {c: r.get(key) for c, r in latest_rows.items() if r.get(key) is not None and not pd.isna(r.get(key))}
        if len(values) >= 3:
            ordered = sorted(values.values(), reverse=direction > 0)
            rank = ordered.index(v) + 1
            third = len(ordered) / 3.0
            rating = "strong" if rank <= third else "weak" if rank > len(ordered) - third else "average"
            basis, detail = "peer rank", f"{rank} of {len(ordered)}"
        else:
            if key.endswith("_growth"):         # a growth rate IS the year-on-year change: judge it directly (same 2% step as _trend)
                sv = v if direction > 0 else -v
                rating = "improving" if sv > 2.0 else "declining" if sv < -2.0 else "stable"
            else:
                rating = _trend(v, None if prev is None else prev.get(key), kind, direction)
            if rating is None:
                continue
            basis, detail = "own trend", "vs last year"
        areas.setdefault(area, []).append({"key": key, "label": label, "value": float(v), "kind": kind,
                                           "rating": rating, "basis": basis, "detail": detail})
    out = {}
    for area in AREA_ORDER:
        items = areas.get(area)
        if not items:
            continue
        score = sum(_SCORE[i["rating"]] for i in items) / len(items)
        peer_based = all(i["basis"] == "peer rank" for i in items)
        word = ("strong" if score > 0.34 else "weak" if score < -0.34 else "average") if peer_based else \
               ("improving" if score > 0.34 else "declining" if score < -0.34 else "stable")
        out[area] = {"rating": word, "score": round(score, 2), "items": items, "basis": "peer rank" if peer_based else "mixed / own trend"}
    return out


def peer_table(df: pd.DataFrame, tickers: list[str], only: list[str] | None = None) -> pd.DataFrame:
    """Latest period of each company side by side, with rank and gap to the median for every metric that has data."""
    rows = {t.upper(): latest(df, t) for t in tickers}
    rows = {t: r for t, r in rows.items() if r}
    if not rows:
        return pd.DataFrame()
    order = HEADLINE + [k for k in METRICS if k not in HEADLINE and not (k.endswith(("_growth", "_qoq")) and k not in SHOWN_GROWTH)
                        and TIER.get(k, 2) <= 2 and k not in VALUATION]
    if only is not None:
        order = [k for k in only if k in METRICS]
    keys = [k for k in order if k in df.columns and any(r.get(k) is not None and not pd.isna(r.get(k)) for r in rows.values())]
    recs = []
    for k in keys:
        vals = {t: r.get(k) for t, r in rows.items() if r.get(k) is not None and not pd.isna(r.get(k))}
        med = statistics.median(vals.values()) if vals else None
        d = DIRECTION.get(k, 0)
        ranked = sorted(vals, key=lambda t: vals[t], reverse=d >= 0) if d != 0 else []
        for t in rows:
            v = vals.get(t)
            recs.append({"metric": k, "label": LABELS[k], "kind": KINDS[k], "ticker": t, "period": rows[t]["period"], "value": v,
                         "rank": (ranked.index(t) + 1) if t in ranked else None, "of": len(ranked) or None,
                         "gap_to_median": None if v is None or med is None else v - med})
    return pd.DataFrame(recs)


def missing_note(df: pd.DataFrame, tickers: list[str]) -> list[str]:
    notes = []
    for t in tickers:
        r = latest(df, t)
        if not r:
            notes.append(f"{t}: no XBRL figures stored yet.")
        elif HEADLINE and all(r.get(k) is None or pd.isna(r.get(k)) for k in HEADLINE):
            notes.append(f"{t}: none of the headline figures is reported in the SEC data for {r['period']}.")
    return notes


if __name__ == "__main__":      # python -X utf8 metrics.py TICKER [TICKER ...]   show the AI's metric plan and what each company has
    import sys

    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    argv = sys.argv[1:]
    edits = [argv[i + 1] for i, a in enumerate(argv) if a in ("--set", "--label", "--drop") and i + 1 < len(argv)]
    want = [a.upper() for a in argv if not a.startswith("--") and a not in edits]
    if not want:
        sys.exit("usage: python -X utf8 metrics.py TICKER [TICKER ...] [--replan]   e.g. python -X utf8 metrics.py JPM GS --replan")
    for i, a in enumerate(argv):                              # --set key="formula"  --label key="Label"  --drop key: no AI call
        if a == "--drop" and i + 1 < len(argv):
            print(drop_from_plan(want, argv[i + 1].strip()))
        if a in ("--set", "--label") and i + 1 < len(argv) and "=" in argv[i + 1]:
            k, v = argv[i + 1].split("=", 1)
            print(edit_plan(want, k.strip(), expr=v if a == "--set" else None, label=v if a == "--label" else None))
    p = replan(want) if "--replan" in sys.argv else plan_for(want)
    print(f"plan source: {p['source']}  ({len(p['items'])} metrics) {p.get('note', '')}")
    for it in p["items"]:
        flags = f"T{it['tier']}" + ("C" if it["chart"] else "-") + ("H" if it["headline"] else "-") + ("G" if it["growth"] else "-") + ("S" if it["summary"] else "-")
        print(f"  {it['key']:28} {it['kind']:5} {it['area']:18} {flags} {it['expr']}")
    for basis in ("10-K", "10-Q"):
        df = table(basis, want)
        for t in want:
            r = latest(df, t) if not df.empty else None
            if r:
                got = sum(1 for it in p["items"] if r.get(it["key"]) is not None and r.get(it["key"]) == r.get(it["key"]))
                print(f"{t:6} {basis:5} {r['period']:9} computed {got}/{len(p['items'])}")
                gaps = [it["key"] for it in p["items"] if it["tier"] <= 2 and not it["key"].endswith(("_growth", "_qoq"))
                        and (r.get(it["key"]) is None or r.get(it["key"]) != r.get(it["key"]))]
                if gaps:
                    print(f"       core/supporting lines this company cannot compute: {', '.join(gaps)}")

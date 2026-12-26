"""Patch metrics.py: (1) reserved _growth/_qoq keys are folded into the base line's growth flag,
(2) the planner rules forbid such keys, (3) new code-only metric_change().  Run from the project folder:
    python patch_metrics_change.py            (makes metrics.py.bak first; safe to run twice)"""
import shutil, sys, pathlib

P = pathlib.Path("metrics.py")
src = P.read_text(encoding="utf-8")
if "def metric_change(" in src:
    sys.exit("already patched - nothing to do")

A1 = '    ok, rejected, seen = [], [], set()\n    env = {}\n'
N1 = '    items, folded = _fold_growth_keys(items)\n    ok, rejected, seen = [], list(folded), set()\n    env = {}\n'
A2 = '    "- growth=true adds year-on-year growth automatically (do not write growth formulas yourself).'
N2 = ('    "- Never create a key that ends in _growth or _qoq: those names are reserved for the automatic growth columns. "\n'
      '    "Set growth=true on the base line instead.\\n"\n') + A2
A3 = 'def available(df: pd.DataFrame, tickers: list[str] | None = None) -> list[str]:'
for a in (A1, A2, A3):
    if src.count(a) != 1:
        sys.exit("anchor not found exactly once (your metrics.py differs from the one I patched):\n" + a[:80])

NEW = '''def _fold_growth_keys(items):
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


'''
src = src.replace(A1, N1).replace(A2, N2).replace(A3, NEW + A3)
compile(src, "metrics.py", "exec")
shutil.copy(P, "metrics.py.bak")
P.write_text(src, encoding="utf-8")
print("metrics.py patched (backup: metrics.py.bak)")
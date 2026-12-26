"""charts.py - every chart in the app (interactive Plotly in the chat, static matplotlib in the Word report).

Sector-agnostic: a chart can show ANY metric that the selected companies actually have (see metrics.available), and
the profitability panel and the revenue "bridge" are built from the lines present in the data, so a bank, a retailer
and a chip maker all get a sensible picture without special cases.
The AI only chooses WHAT to draw (plan()); the numbers always come from metrics.table().
"""
from __future__ import annotations

import contextvars
import json
import math
import re
import zlib
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import metrics as M
import model

SURFACE, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b9b8b2"
_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#4a3aa7", "#eda100", "#008300", "#e34948"]
_active: contextvars.ContextVar[dict] = contextvars.ContextVar("chart_colors", default={})
KINDS = {"trend": "Trend over time", "compare": "Companies compared", "growth": "Change vs a year earlier",
         "panel": "Profitability panel", "waterfall": "Where revenue goes"}
BASES = {"annual": "10-K", "quarterly": "10-Q"}
BASIS_LABEL = {"10-K": "Annual (10-K)", "10-Q": "Quarterly (10-Q)"}


def assign_colors(tickers: list[str]) -> dict[str, str]:
    """Stable colour per company (a hash of the ticker) with no two companies in one chart sharing a colour."""
    out, used = {}, set()
    for t in sorted(tickers):
        i = zlib.crc32(t.encode()) % len(_PALETTE)
        c = next(_PALETTE[(i + k) % len(_PALETTE)] for k in range(len(_PALETTE)) if _PALETTE[(i + k) % len(_PALETTE)] not in used or k == len(_PALETTE) - 1)
        out[t] = c
        used.add(c)
    return out


def color_for(t: str) -> str:
    return _active.get().get(t) or assign_colors([t])[t]


_BRAND_CASE = {"Jpmorgan": "JPMorgan"}              # SEC titles come in capitals; a few brands need their own casing


def _brand(n: str) -> str:
    for a, b in _BRAND_CASE.items():
        n = n.replace(a, b)
    return n


def name(t: str) -> str:
    try:
        import companies
        return _brand(companies.short_name(t))
    except Exception:
        try:
            return _brand(model.company_name(t))
        except Exception:
            return t


def pretty(period: str) -> str:
    if period.startswith("FY"):
        return period
    try:
        return datetime.strptime(period, "%Y-%m").strftime("%b %Y")
    except ValueError:
        return period


def margin_axis(values) -> tuple[float, float, float]:
    """(low, high, step) of ONE shared, zero-based y-axis for several percentage panels, with round ticks and label headroom."""
    v = []
    for x in values:
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            v.append(f)
    if not v:
        return 0.0, 100.0, 20.0
    lo, hi = min(min(v), 0.0), max(max(v), 0.0)
    span = max(hi - lo, 10.0)
    step = next((st for st in (2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if span / st <= 6), 2000)
    hi = hi + 0.12 * span
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    if hi - lo < 10:
        hi = lo + 10
    return float(lo), float(hi), float(step)


def _layout(fig, title, subtitle, height=470, legend=True):
    fig.update_layout(
        title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:{INK2}'>{subtitle}</span>", x=0.01, xanchor="left",
                   font=dict(size=20, color=INK)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK2), margin=dict(l=70, r=130, t=95, b=60),
        showlegend=legend, legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom", font=dict(color=INK)),
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=13), bordercolor=GRID))
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, zeroline=True, zerolinecolor=NEUTRAL, zerolinewidth=1, linecolor=SURFACE, ticks="")
    return fig


def _empty(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=16, color=INK2))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, "No data to chart yet", "", height=320, legend=False)


def _xlabel(t: str, period: str, basis: str) -> tuple[str, str]:
    """(sort key, axis label): annual -> calendar year the fiscal year mostly belongs to; quarterly -> 'Sep 2026'."""
    if basis == "10-K":
        if len(_active.get() or {}) <= 1:                  # one company: its own fiscal-year label, the same as in the table
            return period, period
        a = M.aligned_year(t, period)
        return a, a
    return period, pretty(period)


def _scale(v: float, kind: str) -> float:
    return v if kind == "pct" else v / 1000.0


def _series(df: pd.DataFrame, t: str, key: str, basis: str) -> list[tuple[str, str, float, str]]:
    """[(sort key, axis label, value, own period)] oldest first for one company."""
    sub = df[df["ticker"] == t]
    if key not in sub:
        return []
    out = [(*_xlabel(t, r["period"], basis), float(r[key]), r["period"]) for r in sub.to_dict("records") if pd.notna(r[key])]
    return sorted(out, key=lambda x: x[0])


def _cats(df, tickers, key, basis) -> list[str]:
    seen: dict[str, str] = {}
    for t in tickers:
        for sk, lab, _, _ in _series(df, t, key, basis):
            seen.setdefault(lab, sk)
    return [lab for lab, _ in sorted(seen.items(), key=lambda kv: kv[1])]


# ════════════════════════════════════════════════════════════════════
# PLOTLY
# ════════════════════════════════════════════════════════════════════
def fig_trend(df, tickers, key, basis, bars=False):
    kind = M.KINDS[key]
    label = M.LABELS[key]
    fig, plotted = go.Figure(), 0
    for t in tickers:
        s = _series(df, t, key, basis)
        if not s:
            continue
        plotted += 1
        xs, ys = [x[1] for x in s], [x[2] for x in s]
        yv = [_scale(v, kind) for v in ys]
        custom = [M.fmt(v, kind) + (f" ({p})" if p.startswith("FY") else "") for v, p in zip(ys, [x[3] for x in s])]
        hover = f"<b>{name(t)}</b><br>%{{x}}<br>{label}: %{{customdata}}<extra></extra>"
        if bars:
            fig.add_bar(x=xs, y=yv, name=name(t), marker=dict(color=color_for(t), cornerradius=4, line=dict(color=SURFACE, width=2)),
                        customdata=custom, hovertemplate=hover)
        else:
            fig.add_scatter(x=xs, y=yv, name=name(t), mode="lines+markers", line=dict(color=color_for(t), width=2.5),
                            marker=dict(size=9, color=color_for(t), line=dict(color=SURFACE, width=2)), customdata=custom, hovertemplate=hover)
            fig.add_annotation(x=xs[-1], y=yv[-1], text=name(t), showarrow=False, xanchor="left", xshift=14, font=dict(color=INK, size=13))
    if not plotted:
        return _empty(f"No '{label}' figures are stored for the selected companies."), []
    fig = _layout(fig, f"{label}: {'companies compared' if bars else 'trend'}", f"{BASIS_LABEL[basis]}  -  hover for exact values")
    fig.update_yaxes(title_text="% " if kind == "pct" else ("x" if kind == "x" else "US$ billions"))
    if kind == "pct":
        fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(categoryorder="array", categoryarray=_cats(df, tickers, key, basis))
    if bars:
        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    if kind == "money":
        fig.update_yaxes(rangemode="tozero")
    if basis == "10-K":
        fig.update_xaxes(title_text="Calendar year of fiscal year-end (Jan-Feb year-ends count to the prior year)", title_font=dict(size=11, color=INK2))
    return fig, [t for t in tickers if _series(df, t, key, basis)]


def fig_growth(df, tickers, key, basis):
    """Year-on-year change of a money metric: reads the stored YoY column when there is one, else computes from the series."""
    if M.KINDS[key] != "money":
        return _empty("Growth is shown for money metrics (revenue, net income ...)."), []
    gkey = f"{key}_growth"
    fig, plotted = go.Figure(), 0
    for t in tickers:
        if gkey not in df:
            break
        sub = df[(df["ticker"] == t) & df[gkey].notna()]
        if sub.empty:
            continue
        plotted += 1
        xs = [_xlabel(t, p, basis)[1] for p in sub["period"]]
        ys = [float(v) for v in sub[gkey]]
        fig.add_bar(x=xs, y=ys, name=name(t), marker=dict(color=color_for(t), cornerradius=4, line=dict(color=SURFACE, width=2)),
                    customdata=[f"{v:+.1f}%" for v in ys],
                    hovertemplate=f"<b>{name(t)}</b><br>%{{x}}<br>{M.LABELS[key]} vs a year earlier: %{{customdata}}<extra></extra>")
    if not plotted:
        return _empty("Growth needs two comparable periods; none are stored yet."), []
    fig = _layout(fig, f"{M.LABELS[key]}: change vs a year earlier", f"{BASIS_LABEL[basis]}  -  bars above zero grew, below zero shrank")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(categoryorder="array", categoryarray=_cats(df, tickers, gkey, basis))
    fig.update_yaxes(title_text="% change", ticksuffix="%")
    return fig, tickers


def _lead(df: pd.DataFrame) -> str:
    """The first headline metric the data has (revenue for most companies) - the default metric of a chart."""
    return next((k for k in M.HEADLINE if k in df.columns and df[k].notna().any()), "revenue")


def panel_metrics(df: pd.DataFrame, tickers: list[str], n: int = 4, start: int = 0) -> list[str]:
    """The n percentage ratios to plot: ratios that EVERY company has first (a panel with one company is not a comparison), then the AI's
    chart picks, then other core / supporting rated ratios, in plan order (so the margin ladder - gross, operating, net - is plotted)."""
    cands = [k for k, v in M.METRICS.items() if v[1] == "pct" and v[3] != "Growth" and k in df.columns and not k.endswith(("_growth", "_qoq"))
             and M.TIER.get(k, 2) <= 2 and (v[2] != 0 or k in M.CHART)]
    d = df[df["ticker"].isin(tickers)]
    cover = {k: int(d.groupby("ticker")[k].apply(lambda s: s.notna().any()).sum()) for k in cands}
    need = max(1, (len(tickers) + 1) // 2)
    plan_pos = {k: i for i, k in enumerate(M.METRICS)}
    ranked = sorted([k for k in cands if cover[k] > 0],
                    key=lambda k: (cover[k] < len(tickers), k not in M.CHART, cover[k] < need, M.CHART.index(k) if k in M.CHART else 0, M.TIER.get(k, 2), plan_pos[k]))
    return ranked[start:start + n]


def money_chart_keys(df: pd.DataFrame, n: int = 2) -> list[str]:
    """Money lines the AI wants plotted as bars (operating income, gross profit, net income ...), apart from the lead line."""
    lead = _lead(df)
    return [k for k in M.CHART if M.KINDS.get(k) == "money" and k != lead and k in df.columns and df[k].notna().any()][:n]


def fig_panel(df, tickers, basis):
    keys = panel_metrics(df, tickers)
    if not keys:
        return _empty("No profitability ratios are available for the selected companies."), [], []
    ncols = len(keys) if len(keys) <= 3 else 2
    nrows = -(-len(keys) // ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[M.LABELS[k] for k in keys], horizontal_spacing=0.09, vertical_spacing=0.18)
    all_vals, seen, per_key = [], set(), {}
    cats = sorted({(_xlabel(t, p, basis)) for t in tickers for p in df[df["ticker"] == t]["period"]})
    cats = [lab.replace(" ", "<br>") for _, lab in cats]
    for ci, k in enumerate(keys, start=1):
        for t in tickers:
            s = _series(df, t, k, basis)
            if not s:
                continue
            ys = [x[2] for x in s]
            all_vals += ys
            per_key.setdefault(k, []).extend(ys)
            fig.add_scatter(x=[x[1].replace(" ", "<br>") for x in s], y=ys, name=name(t), mode="lines+markers", row=(ci - 1) // ncols + 1, col=(ci - 1) % ncols + 1,
                            showlegend=t not in seen, legendgroup=t, line=dict(color=color_for(t), width=2.5),
                            marker=dict(size=9, color=color_for(t), line=dict(color=SURFACE, width=2)),
                            customdata=[f"{v:.1f}%" for v in ys],
                            hovertemplate=f"<b>{name(t)}</b><br>%{{x}}<br>{M.LABELS[k]}: %{{customdata}}<extra></extra>")
            seen.add(t)
    lo, hi, step = margin_axis(all_vals)
    fig = _layout(fig, "Profitability and efficiency", f"{BASIS_LABEL[basis]}  -  each ratio on its own scale", height=440 * nrows)
    fig.update_yaxes(ticksuffix="%")
    for ci, k in enumerate(keys, start=1):                                      # each ratio gets its own scale
        klo, khi, kstep = margin_axis(per_key.get(k, []))
        fig.update_yaxes(range=[klo, khi], dtick=kstep, row=(ci - 1) // ncols + 1, col=(ci - 1) % ncols + 1)
    fig.update_xaxes(categoryorder="array", categoryarray=cats, tickangle=0, tickfont=dict(size=11), automargin=True)
    fig.update_layout(margin=dict(l=60, r=40, t=120, b=90), legend=dict(orientation="h", y=-0.16 / nrows, x=0.5, xanchor="center", yanchor="top"))
    for a in fig.layout.annotations:
        a.font = dict(size=14, color=INK)
    return fig, sorted(seen), keys


def bridge_steps(row: dict) -> list[tuple[str, float, str]]:
    """Revenue -> ... -> net income, built only from the totals this company reports (revenue, gross profit, operating
    income, net income); a total that is larger than the previous one is skipped. Deductions are labelled by what they span."""
    anchors = [(k, float(row[k])) for k in ("revenue", "gross_profit", "operating_income", "net_income")
               if row.get(k) is not None and pd.notna(row.get(k))]
    chain = []
    for k, v in anchors:
        if not chain or v <= chain[-1][1]:
            chain.append((k, v))
    if len(chain) < 2:
        return []
    names = {"revenue": "Revenue", "gross_profit": "Gross profit", "operating_income": "Operating income", "net_income": "Net income"}
    deduct = {("revenue", "gross_profit"): "Cost of revenue", ("gross_profit", "operating_income"): "Operating expenses",
              ("operating_income", "net_income"): "Interest, tax and other"}
    steps = [("Revenue", chain[0][1], "absolute")]
    for (ka, va), (kb, vb) in zip(chain, chain[1:]):
        steps += [(deduct.get((ka, kb), "Costs, provisions, tax and other"), -(va - vb), "relative"), (names[kb], vb, "total")]
    return steps


def fig_waterfall(df, tickers, basis):
    use = [(t, M.latest(df, t)) for t in tickers]
    use = [(t, r) for t, r in use if r and bridge_steps(r)]
    if not use:
        return _empty("No revenue and profit lines are stored to build the bridge."), []
    fig = make_subplots(rows=1, cols=len(use), subplot_titles=[name(t) for t, _ in use], horizontal_spacing=0.1)
    for ci, (t, r) in enumerate(use, start=1):
        steps = bridge_steps(r)
        vals = [v / 1000 for _, v, _ in steps]
        fig.add_trace(go.Waterfall(x=[s[0] for s in steps], y=vals, measure=[s[2] for s in steps],
                                   text=[f"${abs(v):,.1f}B" for v in vals], textposition="outside", textfont=dict(color=INK, size=12),
                                   totals=dict(marker=dict(color=color_for(t), line=dict(color=SURFACE, width=2))),
                                   increasing=dict(marker=dict(color=color_for(t))),
                                   decreasing=dict(marker=dict(color=NEUTRAL, line=dict(color=SURFACE, width=2))),
                                   connector=dict(line=dict(color=GRID, width=1)), showlegend=False,
                                   hovertemplate="<b>%{x}</b><br>US$ %{y:,.1f}B<extra></extra>"), row=1, col=ci)
        fig.layout.annotations[ci - 1].update(text=f"<b>{name(t)}</b>  -  {pretty(r['period'])}", font=dict(size=15, color=INK))
    fig = _layout(fig, "Where each revenue dollar goes (latest period)", "Colored bars are totals, gray bars are costs taken away", 480, False)
    fig.update_yaxes(title_text="US$ billions", rangemode="tozero")
    fig.update_xaxes(tickangle=-20)
    fig.update_layout(margin=dict(l=70, r=40, t=140, b=90))
    return fig, [t for t, _ in use]


# ════════════════════════════════════════════════════════════════════
# FINDINGS (plain-language, computed - never written by the AI)
# ════════════════════════════════════════════════════════════════════
def findings(df, tickers, kind, key, basis) -> list[str]:
    out = []
    if kind in ("trend", "compare"):
        k, label = M.KINDS[key], M.LABELS[key]
        latest = {}
        for t in tickers:
            s = _series(df, t, key, basis)
            if not s:
                continue
            _, _, v, p = s[-1]
            latest[t] = v
            line = f"- **{name(t)}:** {label} was **{M.fmt(v, k)}** in {pretty(p)}"
            prev = M.prev_year(p)
            old = next((x[2] for x in s if x[3] == prev), None)
            if old is not None and k == "money" and old > 0:
                g = (v - old) / old * 100
                line += f", {'up' if g >= 0 else 'down'} {abs(g):.1f}% from {M.fmt(old, k)} in {pretty(prev)}"
            elif old is not None and k == "pct":
                line += f" (was {old:.1f}% in {pretty(prev)}, a change of {v - old:+.1f} percentage points)"
            out.append(line + ".")
        if len(latest) == 2 and M.KINDS[key] == "money" and all(v > 0 for v in latest.values()):
            (a, va), (b, vb) = sorted(latest.items(), key=lambda kv: -kv[1])
            out.append(f"- **Side by side:** {name(a)}'s {M.LABELS[key].lower()} is {va / vb:.1f}x {name(b)}'s.")
    elif kind == "growth":
        for t in tickers:
            sub = df[(df["ticker"] == t) & df.get(f"{key}_growth", pd.Series(dtype=float)).notna()] if f"{key}_growth" in df else df.iloc[0:0]
            parts = [f"{'grew' if r[f'{key}_growth'] >= 0 else 'fell'} **{abs(r[f'{key}_growth']):.1f}%** in {pretty(r['period'])}"
                     for r in sub.iloc[::-1].to_dict("records")[:3]]
            if parts:
                out.append(f"- **{name(t)}:** {M.LABELS[key]} " + ", ".join(parts) + " (each compared with the year before).")
    elif kind == "panel":
        for t in tickers:
            r = M.latest(df, t)
            bits = [f"{M.LABELS[k].lower()} {M.fmt(r[k], 'pct')}" for k in panel_metrics(df, [t]) if r and r.get(k) is not None and pd.notna(r.get(k))]
            if bits:
                out.append(f"- **{name(t)}** ({pretty(r['period'])}): " + ", ".join(bits) + ".")
    else:
        for t in tickers:
            r = M.latest(df, t)
            st = bridge_steps(r) if r else []
            if st:
                out.append(f"- **{name(t)}** ({pretty(r['period'])}): of **{M.fmt(st[0][1], 'money')}** revenue, "
                           + "; ".join(f"{M.fmt(abs(v), 'money')} {'is left as ' + n.lower() if m == 'total' else 'goes to ' + n.lower()}" for n, v, m in st[1:]) + ".")
    return out


# ════════════════════════════════════════════════════════════════════
# THE CHART TOOL: the AI picks what to draw, code validates and draws
# ════════════════════════════════════════════════════════════════════
_last: dict[str, dict] = {}


def plan(request: str, tickers: list[str], df_by_basis: dict, last: dict | None = None) -> dict:
    """Spec {kind, metric, basis} for a request, chosen by the language model from the metrics that really exist.
    The reply is validated; anything invalid falls back to the previous chart's setting or a plain revenue chart."""
    last = last or {}
    avail = sorted({k for df in df_by_basis.values() if not df.empty for k in M.available(df, tickers)})
    prompt = ("Choose how to draw a chart for this request. Reply with ONLY JSON: "
              '{"kind": "trend|compare|growth|panel|waterfall", "metric": "<key>", "basis": "annual|quarterly"}.\n'
              "kinds: trend = metric over time (lines); compare = metric as bars side by side; growth = year-on-year change of a money metric; "
              "panel = profitability / efficiency ratios in one picture (metric ignored); waterfall = revenue down to profit (metric ignored).\n"
              f"metric must be one of: {', '.join(avail)}.\n"
              f"Previous chart (use for 'same but ...' follow-ups): {json.dumps(last) if last else 'none'}.\n"
              f"Companies: {', '.join(tickers)}.\nRequest: {request}\nJSON:")
    spec: dict = {}
    try:
        m = re.search(r"\{.*\}", model.get_llm().chat(prompt, use_calculator=False) or "", re.S)
        spec = json.loads(m.group(0)) if m else {}
    except Exception as e:
        model.log.warning("chart planning failed (%s) - using defaults", e)
    kind = spec.get("kind") if spec.get("kind") in KINDS else last.get("kind") or ("compare" if len(tickers) > 1 else "trend")
    basis = BASES.get(spec.get("basis")) or last.get("basis") or "10-K"
    default = next((k for k in M.HEADLINE if k in avail), avail[0] if avail else "revenue")
    key = spec.get("metric") if spec.get("metric") in avail else last.get("metric") or default
    if kind == "compare" and len(tickers) == 1:
        kind = "trend"
    if kind == "growth" and M.KINDS.get(key) != "money":
        kind = "trend"
    return {"kind": kind, "metric": key, "basis": basis}


def draw(tickers: list[str], request: str = "", session_id: str = "default", spec: dict | None = None) -> dict:
    """Entry point for the agents: {spec, figures, text, sources}. `spec` (kind/metric/basis) may be given directly."""
    tickers = [t.upper() for t in tickers]
    dfs = {b: M.table(b, tickers) for b in ("10-K", "10-Q")}
    if all(d.empty for d in dfs.values()):
        return {"spec": {}, "figures": [], "sources": [], "text": "No financial figures are stored yet for " + ", ".join(tickers) + "."}
    spec = spec or plan(request, tickers, dfs, _last.get(session_id))
    df = dfs[spec["basis"]]
    if df.empty:
        other = "10-Q" if spec["basis"] == "10-K" else "10-K"
        if dfs[other].empty:
            return {"spec": spec, "figures": [], "sources": [], "text": f"No {spec['basis']} figures are stored for the selected companies."}
        spec["basis"], df = other, dfs[other]
    _active.set(assign_colors(tickers))
    kind, key, basis = spec["kind"], spec["metric"], spec["basis"]
    shown = tickers
    if kind == "trend":
        fig, shown = fig_trend(df, tickers, key, basis)
    elif kind == "compare":
        fig, shown = fig_trend(df, tickers, key, basis, bars=True)
    elif kind == "growth":
        fig, shown = fig_growth(df, tickers, key, basis)
    elif kind == "panel":
        fig, shown, _ = fig_panel(df, tickers, basis)
    else:
        fig, shown = fig_waterfall(df, tickers, basis)
    if not shown:
        reason = fig.layout.annotations[0].text if fig.layout.annotations else "no data"
        return {"spec": spec, "figures": [], "sources": [], "text": f"I couldn't draw that chart: {reason}"}
    _last[session_id] = spec
    title = {"trend": f"{M.LABELS.get(key, key)} over time", "compare": f"{M.LABELS.get(key, key)}: companies compared",
             "growth": f"{M.LABELS.get(key, key)}: growth vs a year earlier", "panel": "Profitability and efficiency",
             "waterfall": "Where revenue goes"}[kind]
    text = f"### 📊 {title} ({BASIS_LABEL[basis]})\n\n" + "\n".join(findings(df, shown, kind, key, basis))
    note = M.mixed_note(shown)
    text += "\n\n<sub>Figures are US$ from each company's XBRL-tagged filings (SEC)." + (f" {note}" if note else "") + "</sub>"
    return {"spec": spec, "figures": [fig], "text": text, "sources": [f"{name(t)}: stored {basis} filings" for t in shown]}


# ════════════════════════════════════════════════════════════════════
# STATIC CHARTS FOR THE WORD REPORT (matplotlib)
# ════════════════════════════════════════════════════════════════════
def _bars(plt, df, tickers, basis, folder, fname, title, key="revenue"):
    colors = assign_colors(tickers)
    cats = _cats(df, tickers, key, basis)[-6:]
    if not cats:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    shown = [t for t in tickers if _series(df, t, key, basis)]
    w = 0.8 / max(len(shown), 1)
    for i, t in enumerate(shown):
        m = {lab: (v, p) for _, lab, v, p in _series(df, t, key, basis)}
        xs = [j + i * w for j in range(len(cats))]
        ax.bar(xs, [m[c][0] / 1000 if c in m else 0 for c in cats], w, label=name(t), color=colors[t])
        for x, c in zip(xs, cats):
            if c in m:
                v = m[c][0] / 1000
                own = m[c][1].replace("FY20", "FY") + "\n" if basis == "10-K" else ""
                ax.annotate(f"{own}{'-' if v < 0 else ''}${abs(v):,.{0 if abs(v) >= 10 else 1}f}B", (x, v), ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=6.5, xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.set_xticks([j + w * (len(shown) - 1) / 2 for j in range(len(cats))], [c.replace(" ", "\n") for c in cats])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_ylabel("US$ billions")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    if ax.get_ylim()[0] < 0:
        ax.set_ylim(bottom=ax.get_ylim()[0] * 1.15)
    if basis == "10-K":
        ax.set_xlabel("Calendar year of fiscal year-end (Jan-Feb year-ends count to the prior year);\nlabels show each company's own fiscal year", fontsize=8)
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    p = folder / fname
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return str(p)


def _panel_png(plt, df, tickers, basis, folder, fname, title, start=0):
    keys = panel_metrics(df, tickers, 4, start)
    if not keys:
        return None
    colors = assign_colors(tickers)
    cats = [lab for lab in _cats(df, tickers, keys[0], basis)][-6:] or _cats(df, tickers, keys[0], basis)
    ncols = len(keys) if len(keys) <= 3 else 2
    nrows = -(-len(keys) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.2, 3.2 * nrows + 0.3), squeeze=False)
    flat = [a for row in axes for a in row]
    for ax in flat[len(keys):]:
        ax.axis("off")
    for ax, k in zip(flat, keys):
        lo, hi, step = margin_axis([v for t in tickers for _, _, v, _ in _series(df, t, k, basis)])      # each ratio has its own scale
        ends = []
        for t in tickers:
            s = [x for x in _series(df, t, k, basis) if x[1] in cats]
            if not s:
                continue
            xs = [cats.index(x[1]) for x in s]
            ax.plot(xs, [x[2] for x in s], marker="o", color=colors[t], label=name(t))
            ends.append((s[-1][2], xs[-1], t))
        ends.sort()
        close = len(ends) > 1 and (ends[-1][0] - ends[0][0]) < 0.08 * (hi - lo)
        for i, (last, x, t) in enumerate(ends):                                  # end labels sit to the right of the line, apart from each other
            dy = (6 if i == len(ends) - 1 else -6) if close else 0
            ax.annotate(f"{last:.1f}%" if abs(last) < 10 else f"{last:.0f}%", (x, last), textcoords="offset points", xytext=(7, dy),
                        ha="left", va="center", fontsize=7.5, color=colors[t])
        ax.axhline(0, color="#8d8c86", lw=0.9)
        ax.set_ylim(lo, hi)
        ax.set_yticks([lo + i * step for i in range(int(round((hi - lo) / step)) + 1)])
        ax.grid(axis="y", color="#e6e5e1", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.4, max(len(cats) - 1, 1) + 0.9)
        ax.set_xticks(range(len(cats)), [c.replace(" ", "\n") for c in cats])
        ax.tick_params(axis="x", labelsize=7.5)
        ax.tick_params(axis="y", labelsize=8, labelleft=True)
        ax.set_title(M.LABELS[k], fontsize=10)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%" if step >= 1 else f"{v:.1f}%")
        ax.spines[["top", "right"]].set_visible(False)
    handles, names = flat[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.legend(handles, names, loc="lower center", ncol=max(1, len(names)), frameon=False)
    fig.tight_layout(rect=(0, 0.1 / nrows, 1, 0.95))
    p = folder / fname
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return str(p)


def _growth_png(plt, df, tickers, basis, folder, fname, title, key):
    """Grouped bars of a metric's change versus a year earlier (the lead line), last 6 periods."""
    gk = f"{key}_growth"
    cats = _cats(df, tickers, gk, basis)[-6:]
    if not cats or gk not in df.columns:
        return None
    colors = assign_colors(tickers)
    shown = [t for t in tickers if _series(df, t, gk, basis)]
    if not shown:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.8 / len(shown)
    for i, t in enumerate(shown):
        m = {lab: v for _, lab, v, _ in _series(df, t, gk, basis)}
        xs = [j + i * w for j in range(len(cats))]
        ax.bar(xs, [m.get(c, 0) for c in cats], w, label=name(t), color=colors[t])
        for x, c in zip(xs, cats):
            if c in m:
                ax.annotate(f"{m[c]:+.1f}%", (x, m[c]), ha="center", va="bottom" if m[c] >= 0 else "top", fontsize=6.5,
                            xytext=(0, 2 if m[c] >= 0 else -2), textcoords="offset points")
    ax.axhline(0, color="#8d8c86", lw=0.9)
    ax.set_xticks([j + w * (len(shown) - 1) / 2 for j in range(len(cats))], [c.replace(" ", "\n") for c in cats])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_ylabel("% change vs a year earlier")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo * 1.2 if lo < 0 else lo, hi * 1.3)
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    p = folder / fname
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return str(p)


def chart_facts(df, tickers, keys: list[str], basis: str) -> list[str]:
    """What a chart shows, as plain fact lines for the caption: per metric and company, the latest value, the one before it and the change
    (percent for money lines, points for ratios). Every figure is formatted by the metrics engine. Each line is
    'Label | Company | last period | last value | previous period | previous value | change'."""
    out = []
    for k in keys:
        kind = M.KINDS.get(k, "pct")
        for t in tickers:
            s = _series(df, t, k, basis)
            if not s:
                continue
            last = s[-1]
            year_ago = next((x for x in s if x[3] == M.prev_year(last[3])), None)         # seasonal businesses: the same quarter a year earlier
            prev = year_ago or (s[-2] if len(s) > 1 else None)
            ch = ""
            if prev:
                if kind == "pct":
                    ch = f"{last[2] - prev[2]:+.1f} points"
                elif prev[2]:
                    ch = f"{(last[2] / prev[2] - 1) * 100:+.1f}%"
            out.append(" | ".join([M.LABELS.get(k, k), name(t), pretty(last[3]), M.fmt(last[2], kind),
                                   pretty(prev[3]) if prev else "", M.fmt(prev[2], kind) if prev else "", ch]))
    return out


def facts_text(facts: list[str]) -> str:
    """The fact lines as readable sentences-in-a-list (what the AI is shown, and what a figure is checked against)."""
    out = []
    for f in facts:
        lab, co, lp, lv, pp, pv, ch = (f.split(" | ") + [""] * 7)[:7]
        line = f"{lab} - {co}: {lp} {lv}"
        if pp:
            line += f", {pp} {pv}" + (f" (change {ch})" if ch else "")
        out.append(line)
    return "\n".join(out)


def _fallback_caption(facts: list[str]) -> str:
    """Two plain sentences written by code from the facts, used whenever the AI caption is missing or fails its figure check:
    one with the latest values, one with the change against the earlier period."""
    rows = [(f.split(" | ") + [""] * 7)[:7] for f in facts]
    if not rows:
        return ""
    labs = list(dict.fromkeys(r[0] for r in rows))
    lp = rows[0][2]
    pp = next((r[4] for r in rows if r[4]), "")
    now, chg = [], []
    for lab in labs:
        rs = [r for r in rows if r[0] == lab]
        now.append((f"{lab}: " if len(labs) > 1 else "") + ", ".join(f"{r[1]} {r[3]}" for r in rs))
        c = [f"{r[1]} {r[6]}" for r in rs if r[6]]
        if c:
            chg.append((f"{lab}: " if len(labs) > 1 else "") + ", ".join(c))
    out = f"Latest ({lp}): " + "; ".join(now) + "."
    if chg and pp:
        out += f" Change versus {pp}: " + "; ".join(chg) + "."
    return out


def report_charts(tickers: list[str], folder) -> list[dict]:
    """The Word report's charts, at most 8: per basis the lead line as bars, the AI's other money lines as bars, the year-over-year change
    of the lead line, and two profitability/capital panels (the first four ratios, then the next four). Each comes with
    {path, caption, facts, keys}; the facts are what the caption may talk about."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    for basis, word in (("10-K", "Annual"), ("10-Q", "Quarterly")):
        df = M.table(basis, tickers)
        if df.empty:
            continue
        have = [t for t in tickers if t in set(df["ticker"])]
        _active.set(assign_colors(have))
        lead = _lead(df)
        lab = M.LABELS.get(lead, lead).lower()
        p = _bars(plt, df, have, basis, folder, f"chart_revenue_{basis}.png", f"{word} {lab} ({basis})", key=lead)
        if p:
            out.append({"path": p, "caption": f"{word} {lab}. Source: stored {basis} filings (XBRL).", "keys": [lead], "df": df, "have": have, "basis": basis})
        gk = f"{lead}_growth"
        if gk in df.columns and df[gk].notna().any():
            p = _growth_png(plt, df, have, basis, folder, f"chart_growth_{basis}.png", f"{word} {lab}: change vs a year earlier ({basis})", lead)
            if p:
                out.append({"path": p, "caption": f"{word} {lab}, change vs a year earlier. Source: stored {basis} filings (XBRL).", "keys": [gk], "df": df, "have": have, "basis": basis})
        for mk in money_chart_keys(df, 1):
            p = _bars(plt, df, have, basis, folder, f"chart_{mk}_{basis}.png", f"{word} {M.LABELS.get(mk, mk).lower()} ({basis})", key=mk)
            if p:
                out.append({"path": p, "caption": f"{word} {M.LABELS.get(mk, mk).lower()}. Source: stored {basis} filings (XBRL).", "keys": [mk], "df": df, "have": have, "basis": basis})
        for start, what in ((0, "profitability and efficiency ratios"), (4, "additional key ratios")):
            keys = panel_metrics(df, have, 4, start)
            if len(keys) < 2 and start:
                continue
            p = _panel_png(plt, df, have, basis, folder, f"chart_panel{start}_{basis}.png", f"{word} {what} ({basis})", start)
            if p:
                out.append({"path": p, "caption": f"{word} {what}, each on its own scale. Source: stored {basis} filings (XBRL).",
                            "keys": keys, "df": df, "have": have, "basis": basis})
    out = out[:8]
    for c in out:
        c["facts"] = chart_facts(c.pop("df"), c.pop("have"), c["keys"], c["basis"])
    return out


def report_images(tickers: list[str], folder) -> list[tuple[str, str]]:
    """[(png path, caption)] for the Word report (see report_charts)."""
    return [(c["path"], c["caption"]) for c in report_charts(tickers, folder)]


def plotly_report_figs(tickers: list[str]) -> list:
    figs = []
    _active.set(assign_colors(tickers))
    for basis in ("10-K", "10-Q"):
        df = M.table(basis, tickers)
        if df.empty:
            continue
        have = [t for t in tickers if t in set(df["ticker"])]
        figs.append(fig_trend(df, have, _lead(df), basis, bars=True)[0])
        figs.append(fig_panel(df, have, basis)[0])
    return figs[:4]

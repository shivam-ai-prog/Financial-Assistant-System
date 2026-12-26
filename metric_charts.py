"""metric_charts.py - the charts that illustrate a "why did this metric change" answer.

The AI chooses WHICH chart (a kind from KINDS and metrics from the company's own plan); this module draws it from the stored
figures (metrics.table). The AI never supplies a data point. Plotly figures, same look as the rest of the chat.
"""
from __future__ import annotations

import math
from datetime import datetime

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import metrics as M

KINDS = {
    "level_bars": "the metric by period as bars, latest period highlighted and its change labelled",
    "growth_rates": "growth of the metric versus the previous period and versus a year earlier, over time",
    "level_and_ratio": "the metric as bars with a margin or ratio as a line on a second axis (does growth come with better profitability?)",
}
KEEP = 12                                   # periods drawn
_FALLBACK = "#2563eb"


def _color(t: str) -> str:
    try:
        import charts
        return charts.color_for(t)
    except Exception:
        return _FALLBACK


def _pretty(period: str) -> str:
    if period.startswith("FY"):
        return period
    try:
        return datetime.strptime(period, "%Y-%m").strftime("%b %Y")
    except ValueError:
        return period


def _rows(df, t: str, key: str) -> list[tuple[str, float]]:
    sub = df[df["ticker"] == t]
    pts = [(str(p), float(v)) for p, v in zip(sub["period"], sub[key]) if v == v and v is not None] if key in sub.columns else []
    pts.sort(key=lambda x: M._sort_key(x[0]))
    return pts[-KEEP:]


def _scale(values: list[float], kind: str) -> tuple[float, str]:
    """(divisor, axis title). Money is stored in US$ millions."""
    if kind == "money":
        return (1000.0, "US$ billions") if max((abs(v) for v in values), default=0) >= 1000 else (1.0, "US$ millions")
    return 1.0, {"pct": "%", "x": "times", "days": "days", "eps": "US$ per share", "count": "millions of shares"}.get(kind, "")


def _layout(fig, title: str, subtitle: str, height: int = 430):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=60, r=60, t=90, b=50), hovermode="x unified",
                      title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:#6b7280'>{subtitle}</span>", x=0.01, xanchor="left"),
                      legend=dict(orientation="h", y=-0.15, x=0), font=dict(size=13), paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(type="category", showgrid=False)
    return fig


def _prev_label(basis: str) -> str:
    return "previous fiscal year" if basis == "10-K" else "previous quarter"


def _level_bars(t: str, key: str, df, basis: str):
    pts = _rows(df, t, key)
    if len(pts) < 3:
        return None
    kind, label = M.KINDS.get(key, "money"), M.LABELS.get(key, key)
    div, unit = _scale([v for _, v in pts], kind)
    col = _color(t)
    n = len(pts)
    fig = go.Figure(go.Bar(
        x=[_pretty(p) for p, _ in pts], y=[v / div for _, v in pts], text=[M.fmt(v, kind) for _, v in pts], textposition="outside",
        marker=dict(color=[col if i == n - 1 else "rgba(120,120,120,0.35)" for i in range(n)], line=dict(width=0)),
        customdata=[M.fmt(v, kind) for _, v in pts], hovertemplate="%{x}: %{customdata}<extra></extra>", name=label, cliponaxis=False))
    d = M._delta(pts[-1][1], pts[-2][1], kind)
    fig.add_annotation(x=_pretty(pts[-1][0]), y=pts[-1][1] / div, text=f"<b>{d['text']}</b><br>vs {_prev_label(basis)}", showarrow=True,
                       arrowhead=2, ax=-70, ay=-70, font=dict(size=13, color=col), bgcolor="white", bordercolor=col, borderwidth=1)
    fig.update_yaxes(title_text=unit, gridcolor="#eceff3", rangemode="tozero")
    return _layout(fig, f"{label}: {('annual' if basis == '10-K' else 'quarterly')}", "latest period highlighted; change labelled against the period before")


def _changes(allpts: list[tuple[str, float]], kind: str, step) -> list[tuple[str, float]]:
    """[(period, change versus step(period))]: points for ratios, percent for levels (only against a positive base)."""
    idx, out = dict(allpts), []
    for p, v in allpts:
        o = idx.get(step(p))
        if o is None:
            continue
        if kind in ("pct", "x", "days"):
            out.append((p, v - o))
        elif o > 0:
            out.append((p, (v / o - 1) * 100))
    return out


def _growth_rates(t: str, key: str, df, basis: str):
    kind, label = M.KINDS.get(key, "money"), M.LABELS.get(key, key)
    pts = _rows(df, t, key)
    if len(pts) < 3:
        return None
    allpts = sorted([(str(p), float(v)) for p, v in zip(df[df["ticker"] == t]["period"], df[df["ticker"] == t][key]) if v == v],
                    key=lambda x: M._sort_key(x[0]))
    shown = {p for p, _ in pts}
    col = _color(t)
    unit = "points" if kind in ("pct", "x", "days") else "%"
    series = [("vs previous fiscal year", M.prev_year, col)] if basis == "10-K" else [
        ("vs previous quarter", M.prev_quarter, col), ("vs a year earlier", M.prev_year, "#9ca3af")]
    fig = go.Figure()
    for name, step, c in series:
        keep = [(p, y) for p, y in _changes(allpts, kind, step) if p in shown]
        if keep:
            fig.add_trace(go.Scatter(x=[_pretty(p) for p, _ in keep], y=[y for _, y in keep], mode="lines+markers", name=name,
                                     line=dict(color=c, width=3), marker=dict(size=8),
                                     hovertemplate="%{y:+.1f}" + ("" if unit == "points" else "%") + "<extra>" + name + "</extra>"))
    if not fig.data:
        return None
    fig.add_hline(y=0, line_color="#9ca3af", line_width=1)
    fig.update_yaxes(title_text=f"change ({unit})", gridcolor="#eceff3", zeroline=False)
    return _layout(fig, f"{label}: growth", "change versus the period before and versus a year earlier")


def _level_and_ratio(t: str, key: str, ratio: str, df, basis: str):
    pts, rts = _rows(df, t, key), dict(_rows(df, t, ratio))
    pts = [(p, v) for p, v in pts if p in rts]
    if len(pts) < 3:
        return None
    kind, label = M.KINDS.get(key, "money"), M.LABELS.get(key, key)
    rkind, rlabel = M.KINDS.get(ratio, "pct"), M.LABELS.get(ratio, ratio)
    div, unit = _scale([v for _, v in pts], kind)
    col = _color(t)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=[_pretty(p) for p, _ in pts], y=[v / div for _, v in pts], name=label, marker=dict(color="rgba(120,120,120,0.35)"),
                         customdata=[M.fmt(v, kind) for _, v in pts], hovertemplate="%{customdata}<extra>" + label + "</extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=[_pretty(p) for p, _ in pts], y=[rts[p] for p, _ in pts], name=rlabel, mode="lines+markers+text",
                             text=[M.fmt(rts[p], rkind) if i in (0, len(pts) - 1) else "" for i, (p, _) in enumerate(pts)], textposition="top center",
                             line=dict(color=col, width=3), marker=dict(size=8),
                             customdata=[M.fmt(rts[p], rkind) for p, _ in pts], hovertemplate="%{customdata}<extra>" + rlabel + "</extra>"), secondary_y=True)
    fig.update_yaxes(title_text=unit, gridcolor="#eceff3", rangemode="tozero", secondary_y=False)
    rv = [rts[p] for p, _ in pts]
    step = 10 if rkind == "pct" else 1
    lo, hi = math.floor((min(rv) - step * 0.3) / step) * step, math.ceil((max(rv) + step * 0.3) / step) * step
    fig.update_yaxes(title_text=rlabel, ticksuffix="%" if rkind == "pct" else "x", showgrid=False, range=[lo, hi], dtick=step, secondary_y=True)
    return _layout(fig, f"{label} and {rlabel.lower()}", "bars: the level; line: the ratio on the right-hand axis")


def draw(ticker: str, spec: dict, basis: str = "10-Q", df=None):
    """One chart for the AI's choice {"kind", "metric", "ratio"}; None when the stored figures cannot support it."""
    t = ticker.upper()
    kind, key, ratio = spec.get("kind"), spec.get("metric"), spec.get("ratio") or ""
    if kind not in KINDS:
        return None
    df = M.table(basis, [t]) if df is None else df
    if df is None or df.empty or key not in df.columns:
        return None
    if kind == "level_bars":
        return _level_bars(t, key, df, basis)
    if kind == "growth_rates":
        return _growth_rates(t, key, df, basis)
    return _level_and_ratio(t, key, ratio, df, basis) if ratio in df.columns else None
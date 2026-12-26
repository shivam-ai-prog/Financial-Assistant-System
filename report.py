"""
report.py - performance review + financial report for one or more companies (any industry).

  performance_review(tickers)  -> chat-sized: scorecard, YoY / quarterly KPIs, peer table (no LLM, no file)
  financial_report(tickers)    -> full report: all of the above + business overview, key risks, drivers, commentary and
                                  investment considerations (LLM, from the stored filings) + sources. Markdown AND .docx.

All numbers come from metrics.py (XBRL facts, arithmetic only). The AI writes prose and is told to use only the figures it
is given; the reviewer then checks that prose against the tables. Which rows, ratings and charts appear is decided by the
data each company actually has - there are no per-sector rules in this file.
"""
from __future__ import annotations

import os
import re
from datetime import date

import pandas as pd

import charts
import drivers
import frameworks
import facts
import intents
import metrics as M
import model
import reviewer

# ── content blocks: one structure rendered to Markdown (chat) and to Word ────────────────────────────────────
# ("h1"|"h2"|"h3"|"p"|"note", text) | ("bullets", [str]) | ("table", header, rows) | ("img", path, caption)
_BRAND_CASE = {"Jpmorgan": "JPMorgan"}              # SEC titles come in capitals; a few brands need their own casing


def _name(t: str) -> str:
    n = charts.name(t)
    for a, b in _BRAND_CASE.items():
        n = n.replace(a, b)
    return n


def _val(row, key):
    v = row.get(key) if row is not None else None
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else v


def _row_keys(df: pd.DataFrame, only: list[str] | None = None) -> list[str]:
    """Rows of a KPI table: the headline lines first, then every metric the AI planned and the data supports, grouped by area.
    Growth rows are shown for the headline lines only."""
    have = lambda k: k in df.columns and df[k].notna().any()  # noqa: E731
    is_growth = lambda k: k.endswith(("_growth", "_qoq"))  # noqa: E731
    if only is not None:                              # a section of its own (valuation): those lines and their growth, in plan order
        base = [k for k in only if have(k)]
        return base + [g for k in base for g in (f"{k}_growth",) if g in M.METRICS and g in M.SHOWN_GROWTH and have(g)]
    keys = [k for k in M.HEADLINE if have(k) and k not in M.VALUATION]
    for area in M.AREA_ORDER:                          # core and supporting lines by area; detail (tier 3) is appendix-only
        keys += [k for k, spec in M.METRICS.items() if spec[3] == area and k not in keys and have(k)
                 and not is_growth(k) and M.TIER.get(k, 2) <= 2 and k not in M.VALUATION]
    return keys + [k for k in M.METRICS if is_growth(k) and k in M.SHOWN_GROWTH and have(k) and k not in keys
                   and k.rsplit("_", 1)[0] not in M.VALUATION]                                                  # growth rows last


def _kpi_table(df: pd.DataFrame, last_n: int, only: list[str] | None = None) -> tuple[list, list]:
    d = df.tail(last_n + 2)
    keys = _row_keys(d, only)
    if len(d) > 1 and keys:                            # drop a period that is nearly empty (a balance-only year kept for averages)
        fill = d[keys].notna().mean(axis=1)
        lead = next((k for k in M.HEADLINE if k in d.columns), None)
        has_lead = d[lead].notna() if lead else fill >= 0.3
        d = d[((fill >= 0.3) & has_lead) | (d.index == d.index[-1])]
    d = d.tail(last_n)
    header = ["Metric"] + [charts.pretty(p) for p in d["period"]]
    rows = [[M.LABELS[k]] + [M.fmt(_val(r, k), M.KINDS[k]) for r in d.to_dict("records")] for k in _row_keys(d, only)]
    return header, rows


def _takeaways(name: str, ann: pd.DataFrame, qtr: pd.DataFrame) -> list[str]:
    """One sentence per basis from the plan's summary items (chosen by the AI, computed by code)."""
    out = []
    head = [k for k in M.HEADLINE]

    def latest_row(df):
        if df.empty:
            return None
        cols = [k for k in head if k in df.columns]
        d = df.dropna(subset=cols[:1]) if cols else df.iloc[0:0]
        return d.iloc[-1].to_dict() if not d.empty else None

    def lc(label: str) -> str:                         # "Total revenue" -> "total revenue"; "Diluted EPS" -> "diluted EPS"
        return label[:1].lower() + label[1:] if label[1:2].islower() or label[1:2] == " " else label

    def sentence(r, prefix):
        lead = head[0]
        s = f"{prefix}: {lc(M.LABELS[lead])} {M.fmt(r[lead], M.KINDS[lead])}"
        g = _val(r, f"{lead}_growth")
        s += f" ({g:+.1f}% vs prior year)" if g is not None else ""
        bits = [f"{lc(M.LABELS[k])} {M.fmt(_val(r, k), M.KINDS[k])}" for k in M.SUMMARY
                if k != lead and _val(r, k) is not None][:4]
        return s + (", " + ", ".join(bits) if bits else "") + "."

    if not head:
        return out
    r = latest_row(ann)
    if r:
        out.append(sentence(r, f"{name} {charts.pretty(r['period'])}".strip()))
    q = latest_row(qtr)
    if q:
        lead = head[0]
        s = f"{(name + ' latest quarter') if name else 'Latest quarter'} ({charts.pretty(q['period'])}): {lc(M.LABELS[lead])} {M.fmt(q[lead], M.KINDS[lead])}"
        for k, txt in ((f"{lead}_growth", "vs the same quarter last year"), (f"{lead}_qoq", "vs the previous quarter")):
            if _val(q, k) is not None:
                s += f", {q[k]:+.1f}% {txt}"
        out.append(s + ".")
    return out


def _cohort(t: str, tickers: list[str]) -> tuple[list[str], str]:
    """Who a company is rated against: the companies requested if they share an industry, else its stored industry peers."""
    if len(tickers) >= 2 and not M.mixed_note(tickers):
        return tickers, "the companies compared here"
    peers = M.peers_for(t)
    return ([t] + peers, "its industry peers (same SEC industry code)") if peers else ([t], "its own trend")


def _company_blocks(t: str, dfs: dict, tickers: list[str]) -> tuple[list, dict]:
    name = _name(t)
    ann, qtr = (dfs[b][dfs[b]["ticker"] == t] if not dfs[b].empty else dfs[b] for b in ("10-K", "10-Q"))
    blocks: list = [("h2", name)]
    ind = M.industry(t)
    if ind["desc"]:
        blocks.append(("note", f"SEC industry: {ind['desc']} (SIC {ind['sic']})."))
    tk = _takeaways(name, ann, qtr)
    if tk:
        blocks += [("h3", "Key takeaways"), ("bullets", tk)]
    lead = next((k for k in M.HEADLINE if k in ann.columns), None) if not ann.empty else None
    use, label = (ann, "10-K") if lead and ann[lead].notna().any() else (qtr, "10-Q")
    if not use.empty:
        full = dfs[label]
        cohort, who = _cohort(t, tickers)
        sc = M.scorecard(full, t, cohort)
        if sc:
            peer_rated = any(i["basis"] == "peer rank" for a in sc.values() for i in a["items"])
            who = (f"{who} where at least three companies report the metric, otherwise on its own change versus last year"
                   if peer_rated else "its own change versus last year (fewer than three comparable companies report these metrics)")
            score = sum(a["score"] for a in sc.values()) / len(sc)
            overall = "strong" if score > 0.34 else "weak" if score < -0.34 else "average"
            blocks += [("h3", "Performance scorecard"),
                       ("p", f"Areas: " + "; ".join(f"{a} - **{v['rating']}**" for a, v in sc.items())
                        + f". Judged against {who}, based on {charts.pretty(use.iloc[-1]['period'])} ({label})."),
                       ("table", ["Area", "Metric", "Value", "Rating", "Basis"],
                        [[a, i["label"], M.fmt(i["value"], i["kind"]), i["rating"], f"{i['basis']} ({i['detail']})"]
                         for a, v in sc.items() for i in v["items"]]),
                       ("note", "Ratings are relative: rank among the companies named above (top third strong, bottom third weak) when "
                                "at least three have the metric, otherwise the company's own change versus last year. There are no fixed "
                                "thresholds and nothing is tuned to an industry.")]
    if not ann.empty:
        h, rows = _kpi_table(ann, 5)
        blocks += [("h3", "Annual performance and year-over-year trend (10-K)"), ("table", h, rows),
                   ("note", "Every metric is a formula over the company's XBRL data. Returns that divide a flow by a "
                            "balance use the average of the opening and closing balance where the formula says avg(...), otherwise the year-end balance. A row appears only when the company reports the inputs.")]
    if not qtr.empty:
        h, rows = _kpi_table(qtr, 6)
        blocks += [("h3", "Quarterly performance (10-Q)"), ("table", h, rows),
                   ("note", "Quarterly returns and turnover are annualised (quarter x 4). Cash-flow lines for the second and third quarter are the "
                            "year-to-date figure minus the previous year-to-date figure. Growth is shown only when both periods are positive.")]
    if ann.empty and qtr.empty:
        blocks.append(("note", f"No XBRL figures are stored for {name} yet (filings not stored, not tagged, or the SEC data was "
                               "unreachable). Nothing is estimated."))
    return blocks, {"annual": ann, "quarterly": qtr}


def _peer_blocks(tickers: list[str], dfs: dict) -> list:
    blocks: list = []
    for basis, title in (("10-K", "Peer comparison: latest fiscal year (10-K)"), ("10-Q", "Peer comparison: latest quarter (10-Q)")):
        df = dfs[basis]
        if df.empty:
            continue
        pt = M.peer_table(df, tickers)
        if pt.empty or pt["ticker"].nunique() < 2:
            continue
        cols = list(dict.fromkeys(pt["ticker"]))
        per = {t: pt[pt["ticker"] == t].iloc[0]["period"] for t in cols}
        rows = []
        for k, g in pt.groupby("metric", sort=False):
            vals = dict(zip(g["ticker"], g["value"]))
            if all(v is None or pd.isna(v) for v in vals.values()):
                continue
            kind = M.KINDS[k]
            have = [v for v in vals.values() if v is not None and not pd.isna(v)]
            med = pd.Series(have).median() if len(have) >= 2 else None          # one company's value is not a peer median
            best = [_name(r.ticker) for r in g.itertuples() if r.rank == 1 and r.of and r.of > 1]
            if best and len(have) >= 2:                                         # a gap of under 3% is a tie, not a leader
                srt = sorted(have, key=lambda v: -abs(v))
                if abs(srt[0] - srt[1]) <= 0.03 * max(abs(srt[0]), abs(srt[1]), 1e-9):
                    best = []
            rows.append([M.LABELS[k]] + [M.fmt(None if vals[t] is None or pd.isna(vals[t]) else vals[t], kind) for t in cols]
                        + [M.fmt(med, kind), ", ".join(best) or "-"])
        blocks += [("h2", title), ("table", ["Metric"] + [f"{_name(t)} ({charts.pretty(per[t])})" for t in cols] + ["Peer median" if len(cols) > 2 else "Average of the two", "Best"], rows)]
        if M.mixed_note(cols):
            blocks.append(("note", M.mixed_note(cols)))
        ends = {pt[pt["ticker"] == t].iloc[0]["period"] for t in cols}
        if len(ends) > 1 and basis == "10-Q":
            blocks.append(("note", "Latest quarters differ between companies; each ratio is the company's own latest period."))
    return blocks


def _valuation_blocks(tickers: list[str], dfs: dict) -> list:
    """Valuation and share trends from the filings only: per company annual and quarterly tables of the lines the AI flagged as
    valuation lines, and one side-by-side table of the latest period. Empty when the plan flagged none."""
    keys_all = list(M.VALUATION)
    if not keys_all:
        return []
    blocks: list = []
    for t in tickers:
        parts: list = []
        for basis, df, n, title in (("10-K", dfs["10-K"], 4, "Annual (10-K)"), ("10-Q", dfs["10-Q"], 6, "Quarterly (10-Q)")):
            if df.empty:
                continue
            sub = df[df["ticker"] == t]
            if sub.empty:
                continue
            h, rows = _kpi_table(sub, n, keys_all)
            if rows:
                parts += [("h4", title), ("table", h, rows)]
        if parts:
            blocks += [("h3", f"{_name(t)}: valuation and share trends")] + parts
    if len(tickers) > 1:
        for basis, title in (("10-K", "latest fiscal year (10-K)"), ("10-Q", "latest quarter (10-Q)")):
            df = dfs[basis]
            if df.empty:
                continue
            pt = M.peer_table(df, tickers, only=keys_all)
            if pt.empty or pt["ticker"].nunique() < 2:
                continue
            cols = list(dict.fromkeys(pt["ticker"]))
            per = {t: pt[pt["ticker"] == t].iloc[0]["period"] for t in cols}
            rows = []
            for k, g in pt.groupby("metric", sort=False):
                vals = dict(zip(g["ticker"], g["value"]))
                if all(v is None or pd.isna(v) for v in vals.values()):
                    continue
                rows.append([M.LABELS[k]] + [M.fmt(None if vals[t] is None or pd.isna(vals[t]) else vals[t], M.KINDS[k]) for t in cols])
            if rows:
                blocks += [("h3", f"Valuation and share trends side by side: {title}"),
                           ("table", ["Metric"] + [f"{_name(t)} ({charts.pretty(per[t])})" for t in cols], rows)]
    if not blocks:
        return []
    return [("h2", "Valuation and share trends (from the filings)"),
            ("note", "Built only from the filings: share counts, per-share figures, dividends and buybacks, and the market value of the "
                     "public float (shares held by non-affiliates, measured at the end of the second fiscal quarter and reported with "
                     "the 10-K). The filings contain no current share price, so no live price multiples are shown. Public float measures "
                     "are indicative only, because the float excludes shares held by insiders and affiliates.")] + blocks


def _valuation_insights(tables_md: str) -> str | None:
    prompt = ("You are an equity research analyst. Below are TABLES of share and valuation figures computed from SEC filings. Write "
              "the valuation and share-trend insights as exactly 2 short paragraphs of 4-6 sentences each, 140 words maximum in total:\n"
              "1) Annual trends: how the share count, book value per share, EPS, dividends per share and buybacks moved, and what "
              "that says about per-share value, for all companies together.\n"
              "2) Latest quarters and comparison: the same quarterly trends, and where the companies differ on the public-float "
              "based measures.\n"
              "State only what the numbers show: never explain WHY, never say a company is cheap, expensive, overvalued or undervalued, "
              "never recommend buying or selling, and never mention a share price (none is available). The public float value is "
              "measured at mid-year and excludes insiders; call it that, never 'market capitalisation'. Use ONLY numbers that appear "
              "in the tables, copied exactly, attached to the right company and period. Do not calculate anything new. Mention each fact "
              "ONCE. Never mention 'the table'.\n\n"
              f"{tables_md}\n\nInsights:")
    try:
        return model.get_llm().chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("valuation insights skipped: %s", e)
        _AI_ERRORS.append(f"{type(e).__name__}: {str(e)[:160]}")
        return None


def _leaders_text(tickers: list[str], dfs: dict) -> str:
    """Deterministic 'who leads on what' from the peer ranks, so the AI never has to judge directions itself."""
    lines = []
    for basis, label in (("10-K", "Annual"), ("10-Q", "Latest quarter")):
        df = dfs[basis]
        pt = M.peer_table(df, tickers) if not df.empty else pd.DataFrame()
        if pt.empty or pt["ticker"].nunique() < 2:
            continue
        per = []
        for t in dict.fromkeys(pt["ticker"]):
            won = [M.LABELS[r.metric] for r in pt[pt["ticker"] == t].itertuples() if r.rank == 1 and r.of and r.of > 1]
            per.append(f"{_name(t)} leads on: {', '.join(won) if won else 'none'}")
        lines.append(f"LEADERS ({label}; for metrics where LOWER is better, such as leverage or cost ratios, the lower value leads): " + "; ".join(per))
    return "\n".join(lines)


def _fye_line(tickers: list[str]) -> str:
    """Tells the model, from the SEC profile, whether fiscal year-ends differ (so it never states the obvious)."""
    ends = {t: M.industry(t)["fye"] for t in tickers if M.industry(t)["fye"][:2].isdigit()}
    if len(ends) < 2:
        return ""
    months = sorted({int(v[:2]) for v in ends.values()})
    spread = months[-1] - months[0]
    if spread <= 1 or spread >= 11:
        return "FISCAL YEAR-ENDS: the same period for all companies (do not mention fiscal year-ends)."
    return "FISCAL YEAR-ENDS differ (month-day): " + "; ".join(f"{_name(t)} {v[:2]}-{v[2:]}" for t, v in ends.items()) + "."


# ── LLM prose (drawn from the filings, optional) ──────────────────────────────────────────────────────────────
_AI_ERRORS: list[str] = []   # language-model failures during the current report (shown to the reader, never silent)

RISK_TOPICS = ["operations, supply chain and dependence on key suppliers, partners or facilities",
               "competition, customer demand, pricing and changing market conditions",
               "regulation, legal proceedings, compliance and litigation",
               "cybersecurity, data protection and information systems",
               "financial, credit, interest-rate, liquidity, tax and market risk",
               "key people, acquisitions, international operations and macroeconomic conditions"]


def _risk_context(t: str) -> tuple[str, list[str], bool]:
    """One retrieval PER risk topic from Item 1A, merged in document order, so no category is crowded out by
    the others (a single search cannot cover a ~100-page section). Returns (context, sources, relaxed)."""
    name = model.company_name(t)
    prof = intents.profile_from_names(["risk"])
    merged: dict = {}
    relaxed = False
    for topic in RISK_TOPICS:
        hits, info = model.retrieve_ex(f"{topic} risk factors {name}", t, ["10-K"], top_n=4, profile=prof)
        relaxed = relaxed or bool(info.get("relaxed"))
        for h, sc in hits:
            merged.setdefault(h["uid"], (h, sc))
    ordered = sorted(merged.values(), key=lambda x: x[0]["id"])
    if not ordered:
        return "", [], True
    context, sources = model.build_context([ordered], max_chars=36000, interleave=False)
    return context, sources, relaxed


def _filing_prose(t: str, intent_name: str, ask: str) -> tuple[str | None, list[str]]:
    name = model.company_name(t)
    try:
        prof = intents.profile_from_names([intent_name])
        if intent_name == "risk":
            context, sources, relaxed = _risk_context(t)
            if not context or relaxed:
                return None, []
            words, extra = 320, (" Cover each of these categories that the Context supports: operations and supply, competition and demand, "
                                 "regulation and legal, cybersecurity, financial and market risk, people and acquisitions.")
        else:
            hits, info = model.retrieve_ex(f"{ask} {name}", t, ["10-K"], top_n=prof.top_n, profile=prof)
            if not hits or info.get("relaxed"):  # the expected Item is missing/tiny: say nothing rather than guess
                return None, []
            context, sources = model.build_context([hits], max_chars=prof.context_chars, interleave=False)
            words, extra = 220, ""
        prompt = model.QUALITATIVE_PROMPT.format(history="", context=context,
                                                 query=f"{ask} {name}. Maximum {words} words. Use short headed paragraphs.{extra}")
        return model.get_llm().chat(prompt, use_calculator=False), sources
    except Exception as e:
        model.log.warning("report prose (%s/%s) skipped: %s", t, intent_name, e)
        _AI_ERRORS.append(f"{type(e).__name__}: {str(e)[:160]}")
        return None, []


_CAUSE_WORDS = r"(?:demand|pricing power|scale|segment|traction|momentum|mix|operating leverage|efficienc\w*|market share|ai infrastructure)"


def _strip_causes(text: str) -> str:
    """Drop trailing 'reflecting/driven by ...' clauses that explain WHY with causes the tables cannot support."""
    pat = re.compile(rf",?\s+(?:reflecting|demonstrating|indicating|showing|signaling|signalling|driven by|due to|underscoring)\b[^.;\n]*?\b{_CAUSE_WORDS}\b[^.;\n]*", re.I)
    return pat.sub("", text)


def _bulletize(text: str) -> str:
    """'NVIDIA: a. b. c. AMD: d. e.' -> 'NVIDIA:' + one bullet per sentence, 'AMD:' + bullets."""
    text = re.sub(r"(?<=[.!?])\s+(?=[A-Z][\w&' ]{1,40}:\s)", "\n", text)
    out = []
    for ln in text.split("\n"):
        st = ln.strip()
        m = re.match(r"^([A-Z][\w&' ]{1,40}):\s+(.{40,})$", st)
        if (m and not st.startswith("-") and not re.match(rf"^({'|'.join(_HEADS)})$", m.group(1), re.I)
                and len(re.findall(r"[.!?](?:\s|$)", m.group(2))) >= 2):
            out.append(m.group(1) + ":")
            out += ["- " + x for x in re.split(r"(?<=[.!?])\s+", m.group(2).strip()) if x]
        else:
            out.append(ln)
    return "\n".join(out)


def _useful_note(t: str) -> bool:
    """A coverage note is only worth showing if it says something is MISSING (not 'repeated', 'consolidated'...)."""
    return bool(re.search(r"\b(not|no|missing|lack|without|beyond)\b", t, re.I)) and not re.search(
        r"repeat|fragment|consolidat|overlap|duplicate", t, re.I)


def _clean_note(t: str) -> str:
    t = re.sub(r"\bno\s+outside\s+knowledge\s+was\s+used\.?", "", t.strip(), flags=re.I)
    t = re.sub(r"\bthe\s+context\b", "the retrieved filing sections", t, flags=re.I)
    t = re.sub(r"\b(?:in|from)\s+the\s+(?:provided\s+)?context\b", "in the retrieved filing sections", t, flags=re.I)
    t = re.sub(r",?\s*(?:as|per)\s+(?:the\s+)?(?:instructions?|rules?|prompt)\b\.?", ".", t, flags=re.I)
    t = re.sub(r"\bsections\s+does\b", "sections do", t)
    t = re.sub(r"\.\.+", ".", t).strip()
    return t[:1].upper() + t[1:]


_HEADS = ("Overall view", "Bull case", "Bear case", "What would change the view", "What to monitor", "Valuation caveat")


_META_SENTENCE = re.compile(
    r"(?:\b(?:provided|given|supplied)\s+(?:context|tables?|text|data|risk\s+notes?|excerpts?|filing\s+text)\b"
    r"|\bnot\s+(?:discussed|mentioned|addressed)\s+in\s+the\s+(?:context|excerpts?|text)\b"
    r"|\bdrawn\s+directly\s+from\b)", re.I)


def _scrub(text: str) -> str:
    """Removes sentences where the model talks about its own input ('...in the provided context', 'All figures are drawn
    directly from the provided tables') and replaces non-breaking hyphens, which some Word fonts show as boxes."""
    text = (text or "").replace("\u2011", "-").replace("\u2010", "-").replace("\u2060", "")
    out = []
    for para in text.split("\n"):
        sents = re.split(r"(?<=[.!?])\s+", para)
        out.append(" ".join(x for x in sents if not _META_SENTENCE.search(x)))
    return "\n".join(out)


def _prose_blocks(text: str, skip_title: str = "", keep_notes: bool = False) -> list:
    """LLM markdown-ish text -> clean blocks. Removes '(218 words)' / 'Word count: 218' leaks and stray markdown,
    keeps bullets, bolds sub-headings, and turns 'Coverage note:' into an italic note (or drops it)."""
    text = re.sub(r"\(\s*\d+\s+words?\s*\)", "", _scrub(text).strip(), flags=re.I)
    text = re.sub(r"\bword\s+count\s*:\s*\d+\.?", "", text, flags=re.I)
    text = re.sub(r"\s*\((?:per\s+(?:the\s+)?(?:risk\s+notes?|tables?|scorecard)[^)]*)\)", "", text, flags=re.I)
    text = re.sub(r",?\s*\bper\s+the\s+(?:risk\s+notes?|tables?)\b", "", text, flags=re.I)
    text = re.sub(r"\s*\((?:FY\s?\d{4}(?:\s*(?:&|and|,)\s*FY\s?\d{4})*\s*(?:10-K|10-Q)?)\)", "", text)   # '(FY2026 10-K)'
    text = re.sub(r"\(\s*\)", "", text)                      # empty brackets left by removed citations
    text = re.sub(r"[ \t]+([.,;])", r"\1", text)
    text = text.replace("**", "").replace("###", "").replace("##", "")
    blocks: list = []
    seen_heads: set = set()
    for para in re.split(r"\n\s*\n", text):
        lines = [ln.rstrip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        if skip_title and lines[0].strip().lower().rstrip(":") == skip_title.lower():
            lines = lines[1:]
            if not lines:
                continue
        # known section labels ("Bull case: ...") -> bold label + remaining text
        m = re.match(rf"^({'|'.join(_HEADS)})\s*:?\s*(.*)$", lines[0].strip(), re.I)
        if m:
            if m.group(1).lower() not in seen_heads:      # "Bull case" once, company names become sub-labels
                blocks.append(("p", f"**{m.group(1)}**"))
                seen_heads.add(m.group(1).lower())
            lines = ([m.group(2)] if m.group(2) else []) + lines[1:]
        elif len(lines[0]) < 70 and not lines[0].rstrip().endswith((".", ";", ",")) and not lines[0].lstrip().startswith(("-", "*", "•")):
            blocks.append(("p", f"**{lines[0].strip().rstrip(':')}**"))
            lines = lines[1:]
        text_buf: list = []
        bul_buf: list = []

        def flush():
            body = " ".join(text_buf).strip()
            text_buf.clear()
            cov = re.search(r"coverage note\s*:\s*(.*)$", body, re.I | re.S)
            if cov:
                body = body[:cov.start()].strip()
                if keep_notes:
                    if body:
                        blocks.append(("p", body))
                    if _useful_note(cov.group(1)):
                        blocks.append(("note", "Coverage note: risk factors are described qualitatively; the filing "
                                               "gives no quantified exposure."))
                    body = ""
            if body:
                blocks.append(("p", body))
            if bul_buf:
                blocks.append(("bullets", list(bul_buf)))
                bul_buf.clear()

        for ln in lines:
            st = ln.strip()
            if st.startswith(("- ", "* ", "• ")):
                if text_buf:
                    flush()
                bul_buf.append(st[1:].strip())
            elif len(st) < 60 and st.endswith(":"):          # sub-label such as "NVIDIA:" -> bold line
                flush()
                blocks.append(("p", f"**{st.rstrip(':')}**"))
            else:
                if bul_buf:
                    flush()
                text_buf.append(st)
        flush()
    return _fix_counts(blocks)


_NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _fix_counts(blocks: list) -> list:
    """'The Firm reports three segments' followed by four bullets: the number in the sentence is made to match the list."""
    for i in range(len(blocks) - 1):
        if blocks[i][0] == "p" and blocks[i + 1][0] == "bullets":
            n = len(blocks[i + 1][1])
            pat = re.compile(r"\b(" + "|".join(_NUMW.values()) + r"|\d+)(\s+(?:reportable |business |operating |main |major )?(?:segments|divisions|business lines))\s*:?\s*$", re.I)
            m = pat.search(blocks[i][1])
            if m and n in _NUMW and m.group(1).lower() not in (_NUMW[n], str(n)):
                new = str(n) if m.group(1).isdigit() else _NUMW[n]
                blocks[i] = ("p", blocks[i][1][:m.start(1)] + new + blocks[i][1][m.end(1):])
    return blocks


def _adverse(sub: pd.DataFrame):
    """(cur, prev, [worsened ratios as 'Label X from Y'], [negative levels]) from the last two fiscal years of one company. Code decides,
    from each metric's own direction."""
    cur, prev = sub.iloc[-1].to_dict(), sub.iloc[-2].to_dict()
    bad = []
    for k in _row_keys(sub):
        d = M.DIRECTION.get(k, 0)
        if not d or M.TIER.get(k, 2) > 2 or k.endswith(("_growth", "_qoq")):
            continue
        a, b = _val(cur, k), _val(prev, k)
        if a is None or b is None or (a - b) * d >= 0:
            continue
        rel = abs(a - b) / max(abs(b), 1e-9)
        if rel >= 0.02:
            bad.append((rel, f"{M.LABELS[k]} {M.fmt(a, M.KINDS[k])} from {M.fmt(b, M.KINDS[k])}"))
    bad.sort(key=lambda x: -x[0])
    neg = [f"{M.LABELS[k]} {M.fmt(_val(cur, k), M.KINDS[k])}" for k in _row_keys(sub)
           if M.DIRECTION.get(k, 0) == 1 and M.KINDS.get(k) == "pct" and M.TIER.get(k, 2) <= 2
           and not k.endswith(("_growth", "_qoq")) and (_val(cur, k) or 0) < 0]
    return cur, prev, [x[1] for x in bad], neg


def _trend_lines(tickers: list[str], dfs: dict) -> list[str]:
    """Per company: the rated ratios that got WORSE from the previous fiscal year to the latest (code decides, from the
    metric's own direction). The investment view takes its first bear point from here, and never calls these strengths."""
    df = dfs.get("10-K")
    if df is None or df.empty:
        return []
    out = []
    for t in tickers:
        sub = df[df["ticker"] == t]
        if len(sub) < 2:
            continue
        cur, prev, bad, neg = _adverse(sub)
        out.append(f"ADVERSE TRENDS {_name(t)} ({charts.pretty(cur['period'])} vs {charts.pretty(prev['period'])}): "
                   + ("; ".join(bad[:5]) if bad else "none")
                   + (f". NEGATIVE LEVELS in {charts.pretty(cur['period'])}: " + "; ".join(neg[:5]) if neg else ""))
    return out


def _imp(a, b, d):
    """Relative move of a ratio from b to a, signed so that positive = better for the metric's direction d."""
    return (a - b) * d / max(abs(b), 1e-9)


def _case_points(t: str, tickers: list[str], dfs: dict, facts: dict | None = None) -> tuple[list[str], list[str]]:
    """Bull and bear points of one company, built from the tables by code (no AI, so no number can be wrong):
    bull = ratios that improved, ratios where it beats every peer, strong latest-quarter growth;
    bear = ratios that worsened or are negative, weak latest-quarter growth."""
    name = _name(t)
    bull, bear = [], []
    ann, qtr = dfs.get("10-K"), dfs.get("10-Q")
    sub = ann[ann["ticker"] == t] if ann is not None and not ann.empty else None
    if sub is not None and len(sub) >= 2:
        cur, prev, bad, neg = _adverse(sub)
        per = f"({charts.pretty(cur['period'])} vs {charts.pretty(prev['period'])})"
        good = []
        for k in _row_keys(sub):
            d = M.DIRECTION.get(k, 0)
            if not d or M.TIER.get(k, 2) > 2 or k.endswith(("_growth", "_qoq")) or M.KINDS.get(k) not in ("pct", "x", "days"):
                continue
            a_, b_ = _val(cur, k), _val(prev, k)
            if a_ is None or b_ is None:
                continue
            r = _imp(a_, b_, d)
            if r >= 0.02 and not (M.KINDS[k] == "pct" and a_ < 0 and b_ < 0 and abs(a_) > abs(b_)):
                good.append((r, f"{M.LABELS[k]} {M.fmt(a_, M.KINDS[k])} from {M.fmt(b_, M.KINDS[k])}"))
        good.sort(key=lambda x: -x[0])
        if facts is not None:
            facts.update(improved=[x[1] for x in good], period=per, worse=bad, negative=neg)
        if good:
            bull.append(f"{name}: " + "; ".join(x[1] for x in good[:3]) + f" {per}.")
        lead = []
        peers = [x for x in tickers if x != t]
        for k in _row_keys(sub):
            d = M.DIRECTION.get(k, 0)
            if not peers or not d or M.TIER.get(k, 2) > 2 or k.endswith(("_growth", "_qoq")) or M.KINDS.get(k) not in ("pct", "x", "days"):
                continue
            mine = _val(cur, k)
            others = []
            for pt in peers:
                ps = ann[ann["ticker"] == pt]
                others.append(_val(ps.iloc[-1].to_dict(), k) if not ps.empty else None)
            if mine is None or any(o is None for o in others):
                continue
            best = max(others, key=lambda o: o * d)
            r = _imp(mine, best, d)
            if r >= 0.05 and mine * d > 0:
                lead.append((r, f"{M.LABELS[k]} {M.fmt(mine, M.KINDS[k])} vs {M.fmt(best, M.KINDS[k])}"))
        lead.sort(key=lambda x: -x[0])
        if facts is not None:
            facts.update(leads=[x[1] for x in lead])
        if lead:
            bull.append(f"{name}: ahead of its peer in " + "; ".join(x[1] for x in lead[:3]) + f" ({charts.pretty(cur['period'])}).")
        items = (neg[:1] + bad)[:3]
        if items:
            bear.append(f"{name}: " + "; ".join(items) + f" {per}.")
    q = qtr[qtr["ticker"] == t] if qtr is not None and not qtr.empty else None
    if q is not None and not q.empty:
        row = q.iloc[-1].to_dict()
        up, down = [], []
        for k in [c for c in q.columns if isinstance(c, str) and c.endswith("_growth")]:
            if M.DIRECTION.get(k, 0) <= 0 or k not in M.LABELS:
                continue
            v = _val(row, k)
            if v is None:
                continue
            (up if v > 0 else down).append((abs(v), f"{M.LABELS[k]} {M.fmt(v, M.KINDS[k])}"))
        up.sort(key=lambda x: -x[0])
        down.sort(key=lambda x: -x[0])
        if facts is not None:
            facts.update(up=[x[1] for x in up], down=[x[1] for x in down], qperiod=charts.pretty(row["period"]))
        if up:
            bull.append(f"{name}: latest quarter ({charts.pretty(row['period'])}) " + "; ".join(x[1] for x in up[:2]) + ".")
        if down:
            bear.append(f"{name}: latest quarter ({charts.pretty(row['period'])}) " + "; ".join(x[1] for x in down[:2]) + ".")
    return bull, bear


def _qualitative(bullet: str) -> bool:
    """An AI bullet with no figure in it (a risk or a driver in words). Citations in brackets and years do not count as figures."""
    t = re.sub(r"\([^)]*\)", "", bullet)
    t = re.sub(r"\b(?:19|20)\d{2}\b", "", t)
    return not re.search(r"\d", t)


_FIG = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?\s?(?:[BMK]\b|%|x\b)?")


def _fig_values(text: str, strict: bool = False) -> set:
    """The figures in a text as plain numbers (sign, $, commas, units removed). strict: skip years and bare small whole numbers
    (the way a statement is checked); not strict: take everything (the evidence)."""
    out = set()
    for m in _FIG.finditer(text or ""):
        tok = m.group(0).strip()
        num = re.sub(r"[^\d.]", "", tok.replace(",", ""))
        if not num or num == ".":
            continue
        has_unit = bool(re.search(r"[BMK%x$]", tok)) or "." in tok
        if strict and not has_unit and (len(num) <= 2 or 1900 <= int(float(num)) <= 2100):
            continue
        try:
            out.add(round(float(num), 2))
        except ValueError:
            pass
    return out


def _supported_sentences(bullet: str, evidence_vals: set) -> str:
    """Keeps the sentences of a bullet whose every figure appears in the evidence (a sentence with an unknown figure is dropped,
    the rest of the bullet stays)."""
    head, _, body = bullet.partition(":")
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z(])", body.strip()) if body else []
    keep = [x for x in parts if _fig_values(x, strict=True) <= evidence_vals]
    return (head + ": " + " ".join(keep)).strip() if keep else ""


_INTERP = re.compile(r",?\s+(?:indicating|suggesting|reflecting|signall?ing|demonstrating|implying|exposing|showing that|which (?:suggests|indicates|shows|means))\b[^.;]*", re.I)
_LEAD = re.compile(r"\b(leads?|led|ahead of|ahead|outpac\w+|outperform\w*|stronger|higher|better)\b", re.I)
_LAG = re.compile(r"\b(lower|weaker|behind|trails?|lags?|worse)\b", re.I)
_VS = re.compile(r"\b(vs\.?|versus|than|compared (?:to|with))\b", re.I)


_CAUSE = re.compile(r",?\s+(?:indicating|suggesting|reflecting|signall?ing|demonstrating|implying|exposing|showing that|driven by|due to|"
                    r"primarily due to|as a result of|because of|attributable to|offsetting|partly offset by|which (?:suggests|indicates|shows|means))\b"
                    r"((?:[^.;(]|\.(?=\d))*)", re.I)


def _words3(text: str) -> list[str]:
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [" ".join(w[i:i + 3]) for i in range(len(w) - 2)] if len(w) >= 3 else ([" ".join(w)] if w else [])


def _trim_interpretation(sentence: str, evidence_text: str) -> str:
    """A cause or interpretation clause ('..., driven by X', '..., indicating Y') stays only when its wording is found in the evidence
    (management's own explanations are part of it): at least half of its three-word phrases must appear there. Otherwise the clause is
    removed and the facts stay. A sentence naming a technical term the evidence never mentions (CET1, 'cost of equity') is dropped. An
    'MD&A' citation is kept only when a cause clause survived (otherwise it would claim management said something it did not)."""
    low = (evidence_text or "").lower()
    norm = " ".join(re.findall(r"[a-z0-9]+", low))
    for term in re.findall(r"\b[A-Z]{2,}[0-9]\b", sentence):
        if term.lower() not in low:
            return ""
    if "cost of equity" in sentence.lower() and "cost of equity" not in low:
        return ""
    def cut(m):
        sh = _words3(m.group(1))
        return m.group(0) if sh and sum(1 for x in sh if x in norm) * 2 >= len(sh) else ""
    out = _CAUSE.sub(cut, sentence).strip()
    if not _CAUSE.search(out):
        out = re.sub(r"\s*\([^()]*MD&A\)", "", out)
    out = re.sub(r"\s+([.;,])", r"\1", out)
    return out if not out or out[-1] in ".;" else out + "."


def _check_comparisons(text: str, removed: list | None = None) -> tuple[str, int]:
    """Drops a sentence whose 'leads / ahead / higher / lower' claim contradicts the two figures it quotes, or that calls the leader on a
    metric where neither direction is better (loan-to-deposit). Direction comes from the metrics engine, nothing is hard-coded."""
    labels = sorted(((v.lower(), k) for k, v in M.LABELS.items()), key=lambda x: -len(x[0]))
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z(])", text or "")
    keep, dropped = [], 0
    for sent in parts:
        bad = False
        lead, lag = _LEAD.search(sent), _LAG.search(sent)
        if (lead or lag) and (_VS.search(sent) or lead):
            key = next((k for lab, k in labels if lab in sent.lower()), None)
            if key is not None:
                d = M.DIRECTION.get(key, 0)
                nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"\b(?:FY)?20\d\d\b", "", sent))]
                if lead and d == 0 and not lag:
                    bad = True
                elif len(nums) >= 2 and _VS.search(sent) and d != 0 and not (lead and lag):
                    a, b = nums[0], nums[1]
                    better = (a > b) if d > 0 else (a < b)
                    if lead and a != b and not better:
                        bad = True
                    if lag and a != b and better:
                        bad = True
        if bad:
            dropped += 1
            if removed is not None:
                removed.append(sent[:120])
        else:
            keep.append(sent)
    return " ".join(keep), dropped


def _evidence_pack(tickers: list[str], dfs: dict) -> str:
    """Everything the code found for the bull and bear case, per company, in plain lines."""
    out = []
    for t in tickers:
        f: dict = {}
        _case_points(t, tickers, dfs, f)
        per, qp = f.get("period", ""), f.get("qperiod", "latest quarter")
        out.append(f"=== EVIDENCE FOR {_name(t).upper()} ===")
        for title, key in (("Ratios that IMPROVED " + per, "improved"), ("Ratios where it is AHEAD of its peer (latest fiscal year)", "leads"),
                           (f"Latest-quarter growth that is POSITIVE ({qp})", "up"),
                           ("Ratios that got WORSE " + per, "worse"), ("Ratios that are NEGATIVE (latest fiscal year)", "negative"),
                           (f"Latest-quarter growth that is NEGATIVE ({qp})", "down")):
            vals = f.get(key) or []
            out.append(f"{title}: " + ("; ".join(vals) if vals else "none"))
    return "\n".join(out)


def _cases_ai(tickers: list[str], dfs: dict, tables_md: str, risks_md: str, drivers_md: str = "") -> dict:
    """In-depth bull and bear case per company. The AI explains; the figures come from the evidence pack, the tables and the
    filing's own explanations, and every sentence is checked against them afterwards. -> {company name: {'bull': [...], 'bear': [...]}}"""
    if (os.getenv("CASES_AI", "on") or "on").lower() == "off":
        return {}
    pack = _evidence_pack(tickers, dfs)          # only used to check figures and as the fallback; the AI chooses its own evidence
    names = [_name(t) for t in tickers]
    prompt = (
        "You are a buy-side equity analyst writing the BULL CASE and the BEAR CASE for each company below, for an investor who wants real "
        "depth: not a list of numbers but an explanation.\n"
        "YOU choose the evidence: read the TABLES (annual and quarterly metrics, with management's 'What drove the change' notes) and the "
        "RISK NOTES, decide which facts matter most for each company, and build the case on them.\n"
        "For EACH company write 3 or 4 bullets for the bull case and 3 or 4 bullets for the bear case. Every bullet is 2 or 3 sentences: "
        "(1) the point with its figures and their period, (2) WHY it happened, using management's explanations and, for risks, the company's "
        "own risk notes, with the citation in brackets. A third sentence is allowed only when management or the risk notes themselves "
        "state the consequence; otherwise stop after the facts and the cited cause. Never add your own interpretation "
        "('indicating', 'suggesting', 'reflecting' are only for what the filing says), never name a ratio or benchmark that is not in the TABLES.\n"
        "Rules:\n"
        "- Use ONLY the TABLES and RISK NOTES below. Copy every figure exactly as printed, with its own period label "
        "(FY2025 is a year, Sep 2026 a quarter; never attach a quarter label to a year figure or the reverse). Do not calculate new "
        "figures and do not use outside knowledge. Every figure you write is checked by code against the tables; a sentence with an "
        "unknown figure is deleted.\n"
        "- Management's explanations (MANAGEMENT'S EXPLANATIONS below, already verified against the filings) are the ONLY source of causes for "
        "a change: use them for the 'why', in their own words, with their citation. "
        "- A cause may be stated only if management's explanation or the risk notes give it; cite it in brackets, e.g. "
        "(10-Q Sep 2026 MD&A) or (10-K FY2025 Item 1A). Without a stated cause, report the change plainly and do not guess why.\n"
        "- Cover both strengths and weaknesses honestly: anything that worsened or is negative for a company belongs in its bear case, "
        "and the bear case includes at least one risk from that company's own risk notes. Never present a worsening as a strength; say a "
        "company is ahead of its peer only if the tables show both values.\n"
        "- A risk belongs to a company only if it is in that company's block of risk notes.\n"
        "- Balanced and specific; no price targets, no guarantees.\n"
        "Format exactly (no other text):\n"
        "## <company name as given>\nBULL:\n- bullet\n- bullet\nBEAR:\n- bullet\n- bullet\n\n"
        f"Companies: {', '.join(names)}\n\nMANAGEMENT'S EXPLANATIONS:\n{drivers_md[:9000] or 'none available'}\n\n"
        f"TABLES:\n{tables_md[:14000]}\n\nRISK NOTES:\n{risks_md}\n")
    try:
        text = model.get_llm().chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("bull/bear case AI skipped: %s", e)
        return {}
    ev_text = pack + "\n" + tables_md + "\n" + risks_md + "\n" + drivers_md
    ev = _fig_values(ev_text)         # the checker may use anything the tables show
    out: dict = {}
    cur = side = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith("##"):
            nm = line.lstrip("# ").strip()
            cur = next((n for n in names if n.lower() == nm.lower() or nm.lower() in n.lower() or n.lower() in nm.lower()), None)
            side = None
            if cur:
                out.setdefault(cur, {"bull": [], "bear": []})
        elif re.match(r"(?i)^\**bull", line):
            side = "bull"
        elif re.match(r"(?i)^\**bear", line):
            side = "bear"
        elif cur and side and line.startswith(("-", "•", "*")):
            body = line.lstrip("-•* ").strip()
            body = re.sub(r"\.\s*(\((?:[A-Z]{2,4} )?10-[KQ][^)]*\))\.?\s*$", r" \1.", body)        # '... $87.00B. (10-K FY2025).' -> '... $87.00B (10-K FY2025).'
            kept = _supported_sentences(f"{cur}: {body}", ev)
            head_, _, rest_ = kept.partition(":")
            if rest_:
                sents = [_trim_interpretation(x, ev_text) for x in re.split(r"(?<=[.;])\s+(?=[A-Z(])", rest_.strip())]
                rest_, _n = _check_comparisons(" ".join(x for x in sents if x))
                kept = (head_ + ": " + rest_).strip() if rest_.strip() else ""
            if kept and len(kept) > len(cur) + 25:
                out[cur][side].append(kept)
    return out


def _company_lines(t: str, key: str, pts: dict, ai: list, ai_cases: dict | None) -> list[str]:
    """One company's bullets under Bull or Bear (up to 4): the AI's explained bullets (checked against the evidence) first; when it gave
    fewer than three, the code-built points fill the rest unless they only repeat figures already said; the old wording-only bullets last."""
    side = "bull" if key == "bull case" else "bear"
    mine = pts[t][0 if side == "bull" else 1]
    explained = list(((ai_cases or {}).get(_name(t)) or {}).get(side) or [])[:4]
    if len(explained) >= 3:
        return explained
    said = _fig_values(" ".join(explained), strict=True)
    def repeats(x):                                   # a code point is skipped when half or more of its figures were already said
        f = _fig_values(x, strict=True)
        return bool(f) and len(f & said) * 2 >= len(f)
    extra = [x for x in mine if not repeats(x)]
    nm = _name(t).lower()
    words = [x for x in ai if x.lower().startswith(nm + ":") and _qualitative(x)]
    return (explained + extra + words)[:4]


def _lc_label(label: str) -> str:
    """A metric label in running text: lower case, except acronyms such as FCF or EPS."""
    return " ".join(w if (len(w) > 1 and w.isupper()) else w.lower() for w in label.split())


def _monitor_points(t: str, dfs: dict, n: int = 3) -> str:
    """'What to monitor' for one company from the tables: the ratios that moved most between the previous and the latest quarter."""
    q = dfs.get("10-Q")
    if q is None or q.empty:
        return ""
    cands = []
    for k in q.columns:
        if k not in M.LABELS or M.TIER.get(k, 2) > 1 or M.KINDS.get(k) not in ("pct", "x") or k.endswith(("_growth", "_qoq")):
            continue
        ser = charts._series(q, t, k, "10-Q")
        if len(ser) >= 2:
            (_, _, v0, p0), (_, _, v1, p1) = ser[-2], ser[-1]
            cands.append((abs(v1 - v0), k, p0, v0, p1, v1))
    cands.sort(reverse=True)
    parts = [f"{_lc_label(M.LABELS[k])} ({charts.pretty(p1)}: {M.fmt(v1, M.KINDS[k])} vs {charts.pretty(p0)}: {M.fmt(v0, M.KINDS[k])})"
             for _, k, p0, v0, p1, v1 in cands[:n]]
    return f"{_name(t)}: Next quarter " + ", ".join(parts) + "." if parts else ""


def _bear_fallback(inv: list, tickers: list[str], dfs: dict, ai_cases: dict | None = None) -> list:
    """Bull and Bear case: the figures come from the tables (code), the AI only adds points in words (risks from the 10-K).
    Per company at most 3 bullets: the code's first, then the AI's wording-only bullets. A missing section is created."""
    if not inv:
        return inv
    pts = {t: _case_points(t, tickers, dfs) for t in tickers}
    heads = {"bull case": 0, "bear case": 1}
    out, i = [], 0
    seen = set()
    while i < len(inv):
        b = inv[i]
        key = b[1].strip("* ").lower() if b[0] == "p" and isinstance(b[1], str) and b[1].startswith("**") else None
        if key in heads:
            seen.add(key)
            ai = inv[i + 1][1] if i + 1 < len(inv) and inv[i + 1][0] == "bullets" else []
            lines = []
            for t in tickers:
                lines += _company_lines(t, key, pts, ai, ai_cases)
            out.append(b)
            if lines:
                out.append(("bullets", lines))
            i += 2 if ai or (i + 1 < len(inv) and inv[i + 1][0] == "bullets") else 1
            continue
        out.append(b)
        i += 1
    for key, idx in heads.items():
        if key in seen:
            continue
        lines = [x for t in tickers for x in _company_lines(t, key, pts, [], ai_cases)]
        if not lines:
            continue
        block = [("p", "**" + key.capitalize() + "**"), ("bullets", lines)]
        pos = next((n for n, b in enumerate(out) if b[0] == "p" and isinstance(b[1], str) and b[1].strip("* ").lower().startswith("what would change")), len(out))
        out[pos:pos] = block
    for n, b in enumerate(out):                         # every company gets a 'What to monitor' line
        if b[0] == "p" and isinstance(b[1], str) and b[1].strip("* ").lower() == "what to monitor":
            old = list(out[n + 1][1]) if n + 1 < len(out) and out[n + 1][0] == "bullets" else []
            lines = []
            for t in tickers:                            # same format for every company; the AI's own line is kept only without tables
                m_ = _monitor_points(t, dfs)
                lines += [m_] if m_ else [x for x in old if x.lower().startswith(_name(t).lower() + ":")]
            if lines:
                if n + 1 < len(out) and out[n + 1][0] == "bullets":
                    out[n + 1] = ("bullets", lines)
                else:
                    out.insert(n + 1, ("bullets", lines))
            break
    return out


_NUM_SERIES = r"((?:-?\d{1,3}(?:\.\d+)?\s*%?[\s,]+){2,3})"


_ALIASES = {"net interest margin": ("net yield on average interest-earning assets", "net yield on interest-earning assets",
                                     "net interest yield on average interest-earning assets")}     # other names for the same printed ratio


def _label_regex(label: str) -> re.Pattern:
    words = [w for w in re.findall(r"[A-Za-z]+", label.lower()) if w not in ("the", "of", "and")]
    for base, names in _ALIASES.items():
        if base in " ".join(words):
            words_alt = [[w for w in re.findall(r"[A-Za-z]+", n.lower())] for n in names]
            alts = "|".join(r"[\s\-]*".join(re.escape(w) + "s?" for w in ws) for ws in words_alt)
            own = r"[\s\-]*".join(re.escape(w) + "s?" for w in words)
            return re.compile(r"\b(?:" + own + "|" + alts + r")(?:\s*[-–—]\s*managed basis|\s*\(?on an FTE basis\)?)?\s*(?:\([a-z]\))?\s*" + _NUM_SERIES, re.I)
    return re.compile(r"\b" + r"[\s\-]*".join(re.escape(w) + "s?" for w in words) + r"\s*(?:\([a-z]\))?\s*" + _NUM_SERIES, re.I)


def _printed_check(t: str, ann: pd.DataFrame) -> list[str]:
    """Compare each core percentage metric with the same-named ratio PRINTED in the company's latest 10-K text (a row of 2-3 numbers
    after the label). A table value that matches none of the printed rows is shown as a note, never silently."""
    if ann is None or ann.empty:
        return []
    sub = ann[ann["ticker"] == t]
    if len(sub) < 2:
        return []
    recs = sub.tail(3).to_dict("records")[::-1]                       # newest first
    try:
        with model.db() as c:
            rows = c.execute("""SELECT ch.content FROM chunks ch JOIN filings f ON f.id = ch.filing_id
                                WHERE f.ticker=? AND f.form_type='10-K' AND f.filing_date = (SELECT MAX(filing_date) FROM filings
                                WHERE ticker=? AND form_type='10-K')""", (t, t)).fetchall()
    except Exception:
        return []
    text = "\n".join(r[0] for r in rows)
    notes = []
    for k in _row_keys(sub):
        if M.KINDS.get(k) != "pct" or M.TIER.get(k, 2) > 2 or k.endswith(("_growth", "_qoq")):
            continue
        if k == "net_interest_margin" and t in _PRINTED_NIM:
            continue                                                    # it IS the printed figure
        mine = [_val(r, k) for r in recs]
        if mine[0] is None:
            continue
        printed = []
        for m in _label_regex(M.LABELS[k]).finditer(text):
            nums = [float(x) for x in re.findall(r"-?\d{1,3}(?:\.\d+)?", m.group(1))]
            if len(nums) >= 2:
                printed.append(nums)
        if not printed:
            continue
        near = lambda n: any(abs(x - mine[0]) <= 0.3 * max(abs(mine[0]), 1.0) for x in (n[0], n[-1]))  # noqa: E731
        printed = [n for n in printed if near(n)]                      # a row far from our value is another measure (a segment's)
        uniq: list = []
        for n in printed:
            if n not in uniq:
                uniq.append(n)
        printed = uniq
        if not printed:
            continue
        tol = lambda v: max(0.3, 0.03 * abs(v))  # noqa: E731

        def fits(nums):
            for seq in (nums, nums[::-1]):                               # newest first or last
                pairs = [(a, b) for a, b in zip(mine, seq) if a is not None]
                if pairs and all(abs(a - b) <= tol(a) for a, b in pairs):
                    return True
            return False
        if any(fits(n) for n in printed):
            continue
        uniq = list(dict.fromkeys(" / ".join(f"{x:g}" for x in n) for n in printed))
        shown = "; ".join(uniq[:2])
        notes.append(f"{M.LABELS[k]} is {M.fmt(mine[0], 'pct')} here, but the {_name(t)} 10-K prints {shown} - a different definition or "
                     "tag may be used.")
    return notes[:4]


_SAME = re.compile(r"(-?\$?\d[\d,]*(?:\.\d+)?\s?(?:[BMK]\b|%|x\b)?)\s+(?:vs\.?|versus|from)\s+\1(?!\d)", re.I)


def _tidy_bullet(text: str) -> str:
    """Removes what the AI copies from its own input or gets wrong in form: the input's upper-case labels (ADVERSE TRENDS / NEGATIVE LEVELS),
    and 'improved to 0.44x from 0.44x (same)' style clauses where both numbers are identical (nothing moved, so it is not a point)."""
    if re.fullmatch(r"\s*(?:ADVERSE TRENDS|NEGATIVE LEVELS)[^:]{0,40}:?\s*", text):
        return ""
    text = re.sub(r"ADVERSE TRENDS:?\s*", "", text)
    text = re.sub(r"NEGATIVE LEVELS in (FY\d{4}|[A-Za-z]{3} \d{4}):?", r"Negative levels in \1:", text)
    parts = re.split(r"(?<=[;])\s+", text)
    keep = [x for x in parts if not _SAME.search(x) and not re.search(r"\((?:same|unchanged)\)", x, re.I)]
    out = " ".join(keep).strip() if keep else ""
    return re.sub(r"\s*;\s*$", ".", out)


def _cap_bullets(blocks: list, heads: tuple[str, ...] = ("bull case", "bear case"), cap: int = 3) -> list:
    """No more than `cap` bullets per company under the Bull / Bear case headings (bullets start with 'Company:')."""
    out, active, count = [], False, {}
    for b in blocks:
        if b[0] == "p" and isinstance(b[1], str) and b[1].startswith("**"):
            active = b[1].strip("* ").lower() in heads
            count = {}
        if active and b[0] == "bullets":
            keep = []
            for x in b[1]:
                who = x.split(":", 1)[0].strip().lower() if ":" in x[:60] else ""
                count[who] = count.get(who, 0) + 1
                if count[who] <= cap:
                    keep.append(x)
            b = ("bullets", keep)
        out.append(b)
    return out


def _latest_block(tickers: list[str], dfs: dict) -> str:
    """The newest annual and quarterly values of every company, each with its own period label. It comes FIRST in the AI's
    input (so truncation never cuts it) and is the only place the AI may take 'latest quarter' figures from."""
    out = []
    for basis, label in (("10-Q", "LATEST QUARTER"), ("10-K", "LATEST FISCAL YEAR")):
        df = dfs[basis]
        if df.empty:
            continue
        for t in tickers:
            sub = df[df["ticker"] == t]
            if sub.empty:
                continue
            row = sub.iloc[-1].to_dict()
            parts = [f"{M.LABELS[k]} {M.fmt(_val(row, k), M.KINDS[k])}" for k in _row_keys(sub)
                     if _val(row, k) is not None and not k.endswith(("_growth", "_qoq"))]
            out.append(f"{label} ({charts.pretty(row['period'])}) {_name(t)}: " + "; ".join(parts))
            if basis == "10-Q" and len(sub) >= 2:
                prow = sub.iloc[-2].to_dict()
                pp = [f"{M.LABELS[k]} {M.fmt(_val(prow, k), M.KINDS[k])}" for k in _row_keys(sub)
                      if _val(prow, k) is not None and M.TIER.get(k, 2) <= 2 and not k.endswith(("_growth", "_qoq"))]
                out.append(f"PREVIOUS QUARTER ({charts.pretty(prow['period'])}) {_name(t)}: " + "; ".join(pp))
    out += _trend_lines(tickers, dfs)
    return ("PERIOD RULE: every figure keeps the period shown in brackets here. A balance-sheet or capital figure for the latest "
            "quarter comes from the LATEST QUARTER line; never mix one company's quarter with another company's year.\n"
            + "\n".join(out)) if out else ""


_NUMTOK = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?\s?(?:[BMK]\b|%|x\b)?")
_QLAB = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? 20\d\d\b")
_YLAB = re.compile(r"\bFY ?20\d\d\b")


def _period_guard(text: str, latest_block: str, removed: list | None = None) -> tuple[str, int]:
    """Remove a sentence that names a quarter but quotes a figure that exists only as a fiscal-year value (or the reverse)."""
    if not text or not latest_block:
        return text, 0
    tok = lambda x: re.sub(r"[\s,$]", "", x)  # noqa: E731
    q = {tok(x) for ln in latest_block.splitlines() if ln.startswith("LATEST QUARTER") for x in _NUMTOK.findall(ln)}
    y = {tok(x) for ln in latest_block.splitlines() if ln.startswith("LATEST FISCAL YEAR") for x in _NUMTOK.findall(ln)}
    only_q = {t for t in q - y if len(t) >= 4}
    only_y = {t for t in y - q if len(t) >= 4}
    kept, dropped = [], 0
    for sent in re.split(r"(?<=[.;])\s+", text):
        nums = {tok(x) for x in _NUMTOK.findall(sent)}
        has_q, has_y = bool(_QLAB.search(sent)), bool(_YLAB.search(sent))
        if (has_q and not has_y and nums & only_y) or (has_y and not has_q and nums & only_q):
            dropped += 1
            if removed is not None:
                removed.append(sent[:160])
            continue
        kept.append(sent)
    return " ".join(kept), dropped


_REVIEW_LABELS = ("Annual results", "Latest quarter", "Balance sheet and capital")


_DOWN = r"fell|dropped|declined|slipped|decreased|eased|contracted|compressed|narrowed|shrank|lower"
_UP = r"rose|increased|climbed|expanded|improved|grew|widened|higher"


def _fix_directions(text: str) -> str:
    """Code check on wording: 'fell to 25.3% from 25.0%' becomes 'rose'; 'held at 4.1% versus 3.7%' gets a real verb;
    'fell -0.3 points' loses the doubled sign. Only the verb is changed, never a figure."""
    def num(x):
        try:
            return float(re.sub(r"[^\d.\-]", "", x))
        except ValueError:
            return None

    def swap(m):
        a, b = num(m.group(3)), num(m.group(5))
        if a is None or b is None or a == b:
            return m.group(0)
        verb = m.group(1)
        down = bool(re.fullmatch(_DOWN, verb, re.I))
        if down and a > b:
            verb = "rose"
        elif not down and a < b:
            verb = "fell"
        return f"{verb}{m.group(2)}{m.group(3)}{m.group(4)}{m.group(5)}"

    pat = re.compile(r"\b(" + _DOWN + "|" + _UP + r")( (?:to|at) )([-$\d.,]+[%xB]?)( (?:from|versus|vs\.?|against) )([-$\d.,]+[%xB]?)", re.I)
    text = pat.sub(swap, text or "")
    def held(m):
        a, b = num(m.group(1)), num(m.group(3))
        if a is None or b is None or abs(a - b) < 0.05:
            return m.group(0)
        return ("rose to " if a > b else "fell to ") + m.group(1) + m.group(2) + m.group(3)
    text = re.sub(r"\b(?:held|stayed|remained|was steady) at ([-$\d.,]+[%xB]?)( (?:from|versus|vs\.?|against) )([-$\d.,]+[%xB]?)", held, text, flags=re.I)
    text = re.sub(r"\b(" + _DOWN + r") -(\d)", r"\1 \2", text, flags=re.I)
    text = re.sub(r"\b(" + _UP + r") \+(\d)", r"\1 \2", text, flags=re.I)
    return text


def _review_blocks(text: str) -> list:
    """The performance review as three short labelled paragraphs (label in bold, then plain sentences)."""
    out = []
    text = _fix_directions(text)
    text = re.sub(r"\s*\**\b(" + "|".join(_REVIEW_LABELS) + r")\b\**\s*:", r"\n\n\1:", text or "", flags=re.I)      # labels written inline start a new paragraph
    for para in [x.strip() for x in re.split(r"\n\s*\n|\n", text) if x.strip()]:
        m = re.match(r"^\**(" + "|".join(_REVIEW_LABELS) + r")\**\s*:?\**\s*(.*)$", para, re.I)
        if m:
            lab = next(x for x in _REVIEW_LABELS if x.lower() == m.group(1).lower())
            out.append(("p", f"**{lab}**"))
            para = m.group(2).strip()
        if para:
            out.append(("p", para))
    return out


def _commentary(tables_md: str) -> str | None:
    prompt = ("You are an equity research analyst writing a PERFORMANCE REVIEW for a reader who has not seen the tables and is not "
              "an expert. Below are TABLES of figures computed from SEC filings. Write exactly 3 short paragraphs, each starting with "
              "its label, in this order:\n"
              "Annual results: ...\nLatest quarter: ...\nBalance sheet and capital: ...\n"
              "Each paragraph has 3 or 4 SHORT plain sentences (about 20 words at most per sentence), 150 words in total. One idea per "
              "sentence. Name the company in every sentence (never 'it' or 'they'). When you compare two companies put both values in the "
              "same sentence, e.g. 'JPMorgan Chase had a pre-tax margin of 39.8% against 37.5% at Goldman Sachs.' Vary the verbs (had, reported, "
              "grew, fell, held); never start more than two sentences with the same words. Use everyday words; "
              "if you must use a financial term, use it in its simplest form and only once.\n"
              "Annual results: revenue growth (say which company grew faster and by how much), profit and margins.\n"
              "Latest quarter: revenue growth compared with the same quarter last year, and margins.\n"
              "Balance sheet and capital: size of assets and deposits, capital strength, and which company is ahead on which metric.\n"
              "State only what the numbers show: never explain WHY (no 'pricing power', 'cost efficiency', 'demand', "
              "'operating leverage'). Do not use the word 'across'.\n"
              "Never say a company leads or is ahead on a metric that only it has. Use ONLY the metrics listed in the LEADERS lines when "
              "you say a company leads. A higher loan-to-deposit ratio is not a lead. Never repeat a leadership statement. "
              "Mention fiscal year-ends ONLY if the FISCAL YEAR-ENDS line says they differ (one short clause in the first paragraph); "
              "if it says they are the same, never mention fiscal year-ends at all.\n"
              "Rules: use ONLY numbers that appear in the tables, copied exactly, attached to the right company and period "
              "(a year is FY2025, a quarter is Sep 2026; never mix them). Do not calculate anything new. Mention each fact ONCE. Never use "
              "the words 'all', 'every' or 'across' for comparisons. Never mention 'the table', 'the Best column', 'peer table' "
              "or 'scorecard rules'.\n\n"
              f"{tables_md}\n\nPerformance review:")
    try:
        return model.get_llm().chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("commentary skipped: %s", e)
        _AI_ERRORS.append(f"{type(e).__name__}: {str(e)[:160]}")
        return None


def _investment_view(tables_md: str, risks_md: str) -> list | None:
    """Investment considerations: a fundamentals-based view, bull/bear case, what to monitor. Fundamentals only:
    the database has no share prices, so valuation is explicitly out of scope and the text must say so."""
    prompt = (
        "You are a buy-side equity analyst. Using ONLY the tables and risk notes below (figures computed from SEC "
        "filings), write investment considerations. Structure with these bold headings, in this order:\n"
        "Overall view: for EACH company one line: Favourable, Neutral or Cautious on FUNDAMENTALS, judged from BOTH the "
        "levels and the trends in the tables. Scorecard ratings 'improving / stable / declining' describe only the direction "
        "versus last year, never the level: a company with negative profitability or negative cash generation is never "
        "'Favourable' on that basis alone. 'Strong / average / weak' are peer ranks. Give the 2-3 "
        "strongest reasons (copy numbers exactly from the tables). If several companies, say which looks stronger "
        "on fundamentals and which metrics decide it.\n"
        "Bull case: 3 bullets per company.\n"
        "Bear case: EXACTLY 3 bullets for EVERY company (never fewer, never more). The FIRST bullet of each company must state its "
        "weakest figures: copy the figures from that company's 'ADVERSE TRENDS' line, including its NEGATIVE LEVELS, as ONE plain sentence that starts with the company name and a colon (for example 'Intel: operating margin -4.2%, ...'); never print the upper-case labels and never put a label on a line of its own (or write 'no adverse trend in the rated ratios' if it says none). "
        "The other two bullets use ONLY that company's own block of risk notes (each block is labelled "
        "'RISK NOTES FOR <COMPANY> ONLY'). Never attribute a risk to a company unless it appears in that company's block; "
        "never copy one company's risk onto another. Quarterly bear points must use the LATEST quarter, not old quarters.\n"
        "What would change the view: 3 concrete, measurable triggers (e.g. a margin falling below a level).\n"
        "What to monitor: next-quarter items.\n"
        "Valuation caveat: one sentence stating that share prices and valuation multiples are NOT in this data, so "
        "this view says nothing about whether the stock is cheap or expensive, and that this is not personalised "
        "financial advice.\n"
        "When you say which company is stronger or ahead, use ONLY the metrics listed for it in the LEADERS lines "
        "(for leverage and cost ratios LOWER is better, so a higher ratio is NOT a strength). "
        "Use '- ' bullets, one point per bullet, under each company label. "
        "Write each heading ONCE (never repeat 'Bull case' or 'Bear case' per company); under it, start each company's "
        "bullets with the company name followed by a colon. Never write '(per risk notes)', 'per the tables' or similar "
        "references: just state the point. "
        "Rules: be balanced and specific; never guarantee returns or give a price target; do not invent numbers; "
        "ONLY use metrics that appear in the tables. Do NOT mention business segments, product lines "
        "or any figure that is not in the tables. Do NOT state WHY a number moved "
        "(pricing power, demand, mix, operating leverage) unless that cause is written in the risk notes; just report the "
        "change. A trigger under 'What would change the view' may only compare a metric with a value already in the tables "
        "(for example 'if pre-tax margin falls below its FY2025 level of 39.8%'), never a new threshold number. Each figure keeps its own "
        "period label: never attach a quarter label to an annual value or compare one company's quarter with another's year. "
        "'What to monitor' must also use only table metrics or the named risks, and must quote the LATEST QUARTER values from the "
        "LATEST QUARTER lines (never an annual figure under a quarter label). A comparison inside one bullet must use two periods of the "
        "SAME length that are next to each other in the tables (this year vs last year, this quarter vs last quarter): never "
        "compare a year with a quarter, never skip years that have n/a, never call a quarter-to-quarter swing a trend. "
        "If a figure is n/a for the earlier period, state only the latest value. "
        "Never present as a strength, positive or advantage a metric that appears in that company's 'ADVERSE TRENDS' line, and never say "
        "a company leads or is ahead on a metric that the other company does not have (no value = no comparison). Bull case: EXACTLY 3 bullets per company. "
        "Do not call one company 'stronger' overall if the other leads on return on equity or efficiency: say which metrics each leads on. "
        "do not calculate new figures; do not say one company wins 'across all' metrics.\n\n"
        f"TABLES:\n{tables_md}\n\nRISK NOTES:\n{risks_md}\n\nInvestment considerations:")
    try:
        text = model.get_llm().chat(prompt, use_calculator=False)
        return _prose_blocks(_strip_causes(_bulletize(text)))
    except Exception as e:
        model.log.warning("investment view skipped: %s", e)
        _AI_ERRORS.append(f"{type(e).__name__}: {str(e)[:160]}")
        return None


def _drop_empty_heads(blocks: list) -> list:
    """Removes a section label (Bull case, Bear case, ...) - and the company labels under it - when no text is left in that
    section (the reviewer may have deleted every statement)."""
    heads = {h.lower() for h in _HEADS}
    label = lambda b: b[1].strip("*").strip().rstrip(":").lower() if b[0] == "p" and re.fullmatch(r"\*\*[^*]+\*\*", b[1] or "") else None  # noqa: E731
    out, section = [], []

    def close():
        if any(b[0] == "bullets" or (b[0] == "p" and label(b) is None) for b in section[1:]):
            out.extend(section)
        section.clear()

    for b in blocks:
        if label(b) in heads:
            close()
        section.append(b)
    close()
    return out


def _appendix(tickers: list[str]) -> list:
    """Audit appendix: how every metric is calculated (the AI's plan), so any figure can be traced to XBRL concepts."""
    try:
        plan = M.plan_for(tickers)
    except Exception as e:
        model.log.warning("appendix skipped, no plan: %s", e)
        return [("h2", "Appendix: how each metric is calculated"), ("note", f"The metric definitions could not be loaded ({type(e).__name__}).")]
    try:
        defs = M.definitions(tickers)
    except Exception as e:                                    # never drop the appendix silently: fall back to the plan's own formulas
        model.log.warning("appendix inputs failed (%s) - listing formulas only", e)
        defs = [(i["label"], i["expr"], i["area"] + (" (detail)" if i.get("tier") == 3 else ""), "") for i in plan.get("items", [])]
    if not defs:
        return [("h2", "Appendix: how each metric is calculated"), ("note", "No metrics were computed for this report, so there is nothing to list.")]
    note = ("The metrics in this report were chosen by the AI for these companies' businesses from the data they report; every "
            "value is computed by code from XBRL facts that were checked against the filing text. Formulas use XBRL concept names "
            "(kind: money = US$, pct = percent, x = multiple, eps = US$ per share). Where companies tag the same measure differently, "
            "the last column shows which tag each company's figure came from.")
    if plan.get("note"):
        note += " " + plan["note"]
    return [("h2", "Appendix: how each metric is calculated"), ("note", note),
            ("table", ["Metric", "Formula", "Area", "Inputs used (where they differ)"], [list(d) for d in defs])]


# ── rendering ──────────────────────────────────────────────────────────────────────────────────────────────────
def to_markdown(blocks: list) -> str:
    out = []
    for b in blocks:
        k = b[0]
        if k in ("h1", "h2", "h3"):
            out.append(f"{'#' * int(k[1])} {b[1]}\n")
        elif k == "p":
            out.append(b[1] + "\n")
        elif k == "note":
            out.append(f"> {b[1]}\n")
        elif k == "bullets":
            out.append("\n".join(f"- {x}" for x in b[1]) + "\n")
        elif k == "table":
            h, rows = b[1], b[2]
            out.append("| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n"
                       + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n")
    return "\n".join(out)


def to_docx(blocks: list, path, images: list[tuple[str, str]], title: str) -> str:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import RGBColor

    NAVY = RGBColor(0x1F, 0x38, 0x64)
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for sname, size in (("Title", 24), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        st = doc.styles[sname]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = NAVY
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.8)
    sec.top_margin = sec.bottom_margin = Inches(0.8)

    def field(par, code):                                       # page number field
        run = par.add_run()
        for typ, txt in (("begin", None), (None, code), ("end", None)):
            if typ:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), typ)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = txt
            run._r.append(el)
        run.font.size = Pt(8.5)

    hp = sec.header.paragraphs[0]
    hr = hp.add_run(title)
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run("Generated from SEC filings - not personalised advice  |  Page ")
    fr.font.size = Pt(8.5)
    field(fp, "PAGE")

    def shade(cell, hex_fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_fill)
        tcPr.append(shd)

    def add_runs(par, text):
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
            if part:
                par.add_run(part).bold = bool(i % 2)

    img_after_first_h2 = list(images)
    for b in blocks:
        k = b[0]
        if k == "h1":
            h = doc.add_heading(b[1], 0)
            h.paragraph_format.space_after = Pt(4)
        elif k in ("h2", "h3"):
            doc.add_heading(b[1], int(k[1]) - 1)
        elif k == "p":
            add_runs(doc.add_paragraph(), b[1])
        elif k == "note":
            p = doc.add_paragraph()
            r = p.add_run(b[1])
            r.italic = True
            r.font.size = Pt(9)
        elif k == "bullets":
            for x in b[1]:
                add_runs(doc.add_paragraph(style="List Bullet"), x)
        elif k == "table":
            h, rows = b[1], b[2]
            t = doc.add_table(rows=1, cols=len(h))
            t.style = "Table Grid"
            for i, c in enumerate(h):
                t.rows[0].cells[i].text = str(c)
                shade(t.rows[0].cells[i], "1F3864")
                for run in t.rows[0].cells[i].paragraphs[0].runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                if i:
                    t.rows[0].cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for ri, r in enumerate(rows):
                cells = t.add_row().cells
                if ri % 2:
                    for c_ in cells:
                        shade(c_, "EEF2F8")
                for i, c in enumerate(r):
                    cells[i].text = str(c)
                    if i:
                        cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for row in t.rows:
                for c in row.cells:
                    for par in c.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(8.5)
            doc.add_paragraph()
        elif k == "img" and b[1]:
            doc.add_picture(b[1], width=Inches(6.2))
            cap = doc.add_paragraph(b[2])
            cap.runs[0].italic = True
            cap.runs[0].font.size = Pt(9)
    doc.core_properties.title = title
    doc.save(str(path))
    return str(path)

# ── public API ──────────────────────────────────────────────────────────────────────────────────────────────────
DISCLAIMER = ("This report is generated automatically from SEC filings. Figures come from the filings' XBRL data and are checked "
              "against the filing text, but may contain errors: verify important numbers against the filings. It is an analysis "
              "aid, not personalised financial advice.")


_PRINTED_NIM: dict[str, str] = {}      # ticker -> note, for companies whose margin is the figure printed in the 10-K


def _printed_series(t: str, label: str) -> list[float] | None:
    """A ratio printed in the latest 10-K as a row of 3 numbers, newest first (JPM: 'Net yield on average interest-earning assets - managed
    basis  2.50 %  2.63 %  2.70 %'). None when the text has no such row."""
    try:
        with model.db() as c:
            rows = c.execute("""SELECT ch.content FROM chunks ch JOIN filings f ON f.id = ch.filing_id
                                WHERE f.ticker=? AND f.form_type='10-K' AND f.filing_date = (SELECT MAX(filing_date) FROM filings
                                WHERE ticker=? AND form_type='10-K')""", (t, t)).fetchall()
    except Exception:
        return None
    text = "\n".join(r[0] for r in rows)
    for m in _label_regex(label).finditer(text):
        nums = [float(x) for x in re.findall(r"-?\d{1,3}(?:\.\d+)?", m.group(1))]
        if len(nums) == 3 and all(0 < x < 15 for x in nums):
            return nums
    return None


def _apply_printed_margin(dfs: dict, tickers: list[str]) -> dict:
    """The margin a company prints (net yield on average interest-earning assets) beats any rebuild from XBRL tags, because the tags
    cannot give the company's own earning-asset base (trading assets are not tagged). For such a company the annual row is the printed
    figure and the quarterly row is left empty (the 10-Q prints several margins: quarter, nine months, FTE, managed)."""
    _PRINTED_NIM.clear()
    k = "net_interest_margin"
    ann, qtr = dfs["10-K"], dfs["10-Q"]
    if ann.empty or k not in ann.columns:
        return dfs
    ann, qtr = ann.copy(), qtr.copy()
    for t in tickers:
        ser = _printed_series(t, "Net interest margin")
        if not ser:
            continue
        idx = list(ann[ann["ticker"] == t].index)              # table rows come oldest to newest
        if not idx:
            continue
        ann.loc[idx, k] = float("nan")
        for i, v in zip(idx[::-1], ser):                 # newest period first
            ann.loc[i, k] = v
        if not qtr.empty and k in qtr.columns:
            qtr.loc[qtr["ticker"] == t, k] = float("nan")
        _PRINTED_NIM[t] = (f"Net interest margin for {_name(t)} is the figure printed in its 10-K (net yield on average interest-earning "
                           "assets); quarterly values are not shown because the 10-Q prints several different margins.")
    return {"10-K": ann, "10-Q": qtr}


def _prepare(tickers: list[str]) -> dict:
    for t in tickers:
        try:
            model.ensure_filings(t, ["10-K", "10-Q"])
        except Exception as e:
            model.log.warning("ensure_filings(%s) failed: %s", t, e)
    facts.ensure_facts()
    return _apply_printed_margin({b: M.table(b, tickers) for b in ("10-K", "10-Q")}, tickers)


def _sources(tickers: list[str]) -> list[str]:
    return [f"{charts._brand(model.company_name(f['ticker']))} {f['form_type']} - period ended {f.get('period_end')}, filed {f.get('filing_date')} "
            f"({f['accession_no']})" for f in model.list_filings() if f["ticker"] in tickers and f["form_type"] in ("10-K", "10-Q")]


def performance_review(tickers: list[str]) -> dict:
    dfs = _prepare(tickers)
    blocks: list = []
    infos = {}
    for t in tickers:
        b, infos[t] = _company_blocks(t, dfs, tickers)
        blocks += b
    if len(tickers) > 1:
        blocks += _peer_blocks(tickers, dfs)
    pn = M.plan_note(tickers)
    if pn:
        blocks.append(("note", pn))
    blocks.append(("note", "All figures are US$ from XBRL data of stored SEC filings. Say \"generate a financial report for <company>\" "
                           "for the full document."))
    title = "Performance review - " + " vs ".join(_name(t) for t in tickers)
    try:
        figs = charts.plotly_report_figs(tickers)
    except Exception as e:
        model.log.warning("report charts skipped: %s", e)
        figs = []
    return {"markdown": to_markdown([("h1", title)] + blocks), "charts": figs, "file": None, "sources": _sources(tickers), "infos": infos}


_HYPE = re.compile(r"\b(sharply|surged?|jumped?|soared?|plunged?|slightly|dramatic\w*|significant\w*|strong\w*|weak\w*|every|all|across|"
                   r"climbed|skyrocket\w*|collapsed?|robust|impressive)\b", re.I)    # adjectives the figures do not prove


def _chart_notes(chs: list[dict]) -> list[str]:
    """Two plain lines under each chart. The code writes the facts; one AI call words them for all charts at once; every figure in the AI's
    lines is checked against that chart's facts, and a line that fails is replaced by the code-written one. -> one text per chart."""
    fallback = [charts._fallback_caption(c.get("facts") or []) for c in chs]
    if not chs or (os.getenv("CHART_NOTES", "on") or "on").lower() == "off":
        return fallback
    blocks = "\n\n".join(f"CHART {i + 1}: {c['caption'].split('. Source')[0]}\nFACTS:\n" + charts.facts_text(c.get("facts") or []) for i, c in enumerate(chs))
    prompt = ("You explain charts in a financial report to a reader who is not an expert. For EACH chart below write exactly TWO plain "
              "sentences: sentence 1 gives the latest values in natural wording (for example \"JPMorgan Chase's revenue was $182.45B in FY2025, "
              "against $58.28B at Goldman Sachs\"), sentence 2 says whether each figure rose or fell against the earlier period and by how much (use the sign and the change shown; never write the word 'changed'; never restate the sentence-1 figures as a rise or fall between the same two numbers - give the size of the move, such as +4.7% or -1.3 points). If the chart has "
              "several metrics, mention only the two or three most important ones, 60 words at most in total. Name the company in every sentence, use everyday words, at most 25 words per sentence. Use ONLY the "
              "FACTS of that chart, copy every figure exactly with its period label (a year such as FY2025, a quarter such as Sep 2026), "
              "calculate nothing, and never explain why anything happened. Every sentence must contain at least one figure from the facts; "
              "use no intensity words (no 'sharply', 'surged', 'slightly', 'strong', 'every').\n"
              "Format exactly, one line per chart and nothing else:\n1: <two sentences>\n2: <two sentences>\n\n" + blocks)
    try:
        text = model.get_llm().chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("chart notes skipped: %s", e)
        return fallback
    out = list(fallback)
    for line in (text or "").splitlines():
        m = re.match(r"^\s*\**(\d+)\**\s*[:.)]\s*(.+)$", line)
        if not m or not 1 <= int(m.group(1)) <= len(chs):
            continue
        i, note = int(m.group(1)) - 1, _fix_directions(m.group(2).strip())
        fv = _fig_values(note, strict=True)
        ok = (fv <= _fig_values(charts.facts_text(chs[i].get("facts") or [])) and len(fv) >= 2 and not _HYPE.search(note)
              and len(note.split()) <= 70)
        n_sent = len(re.findall(r"[.!?](?:\s|$)", note))
        kept, dropped = _check_comparisons(note)
        if ok and 1 <= n_sent <= 3 and not dropped:
            out[i] = note
    return out


def _multi_year(t: str, ann: pd.DataFrame) -> list[str]:
    """The company's own multi-year story from the annual table: first fiscal year to last, per core line. Code only, no AI."""
    sub = ann[ann["ticker"] == t].sort_values("period") if "ticker" in ann.columns else ann.sort_values("period")
    sub = sub.tail(4)                                   # the same four years as the annual table
    if len(sub) < 3:
        return []
    out = []
    for k in _row_keys(sub):
        if M.TIER.get(k, 2) > 1 or k.endswith(("_growth", "_qoq")) or len(out) >= 6:
            continue
        d = sub[["period", k]].dropna()
        if len(d) < 3:
            continue
        (p0, v0), (p1, v1) = d.iloc[0].tolist(), d.iloc[-1].tolist()
        kind, lab = M.KINDS.get(k, "pct"), M.LABELS.get(k, k)
        yrs = (int(re.sub(r"\D", "", p1)[:4]) - int(re.sub(r"\D", "", p0)[:4])) if re.sub(r"\D", "", p0) and re.sub(r"\D", "", p1) else 0
        if kind == "pct":
            out.append(f"{lab}: {M.fmt(v0, kind)} in {p0} to {M.fmt(v1, kind)} in {p1} ({v1 - v0:+.1f} points).")
        elif kind in ("money", "eps") and v0 > 0 and v1 > 0 and yrs > 0:
            out.append(f"{lab}: {M.fmt(v0, kind)} in {p0} to {M.fmt(v1, kind)} in {p1} ({(v1 / v0 - 1) * 100:+.1f}% in total, "
                       f"{((v1 / v0) ** (1 / yrs) - 1) * 100:.1f}% a year).")
        elif kind in ("money", "eps"):
            out.append(f"{lab}: {M.fmt(v0, kind)} in {p0} to {M.fmt(v1, kind)} in {p1}.")
    return out


def _key_metrics(tickers: list[str], infos: dict) -> list:
    """A box of the headline figures side by side (latest fiscal year of each company)."""
    keys = []
    for k in list(M.HEADLINE) + list(M.SUMMARY):
        if k not in keys and k in M.LABELS and not k.endswith(("_growth", "_qoq")):
            keys.append(k)
    rows, header, latest = [], ["Metric"], {}
    for t in tickers:
        a = infos[t]["annual"]
        lead = next((k for k in keys if k in a.columns), None)
        r = a.dropna(subset=[lead]).iloc[-1].to_dict() if lead and not a.empty and a[lead].notna().any() else None
        latest[t] = r
        header.append(f"{_name(t)} ({charts.pretty(r['period'])})" if r else _name(t))
    for k in keys[:8]:
        vals = [M.fmt(_val(latest[t], k), M.KINDS.get(k, "pct")) if latest[t] else "n/a" for t in tickers]
        if any(v != "n/a" for v in vals):
            rows.append([M.LABELS[k]] + vals)
    return [("h3", "Key metrics at a glance"), ("table", header, rows)] if rows else []


def _frameworks_ai(fw_md: str) -> list:
    """One short AI paragraph per company that reads the five frameworks TOGETHER (what DuPont, ROIC, Altman, Beneish and cash-flow quality say
    in combination). Every figure must come from the code-computed readings; a paragraph whose figures do not match is dropped."""
    if not fw_md.strip() or (os.getenv("FRAMEWORKS_AI", "on") or "on").lower() == "off":
        return []
    prompt = ("You are an equity analyst. Below are results of five analytical frameworks computed by code from a company's filings: DuPont "
              "(why return on equity moves), ROIC against the cost of debt, Altman Z-score (distress), Beneish M-score (earnings-manipulation "
              "indicator) and cash-flow quality. For EACH company write ONE paragraph of 3 or 4 plain sentences (at most 110 words) that reads "
              "them TOGETHER: for example whether a rising ROE comes from margin, efficiency or leverage, and whether cash flow and the "
              "distress and manipulation indicators support that picture. Use ONLY the figures given, copied exactly with their year; "
              "calculate nothing; never explain why anything happened; say a score is an indicator, not proof. Where a framework is missing "
              "say it could not be computed. No intensity words.\n"
              "Format exactly:\n## <company name as given>\n<paragraph>\n\n" + fw_md)
    try:
        text = model.get_llm().chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("frameworks reading skipped: %s", e)
        return []
    ev = _fig_values(fw_md)
    out, cur, buf = [], None, []
    def flush():
        if cur and buf:
            para = " ".join(buf).strip()
            sents = re.split(r"(?<=[.;])\s+(?=[A-Z(])", para)
            keep = [x for x in sents if _fig_values(x, strict=True) <= ev and not _HYPE.search(x)]
            if len(keep) >= 2:
                out.append(("p", f"**{cur}**"))
                out.append(("p", " ".join(keep)))
    for line in (text or "").splitlines():
        if line.strip().startswith("##"):
            flush()
            cur, buf = line.strip().lstrip("# ").strip(), []
        elif line.strip() and cur:
            buf.append(line.strip())
    flush()
    return out


def financial_report(tickers: list[str]) -> dict:
    _AI_ERRORS.clear()
    dfs = _prepare(tickers)
    names = " vs ".join(_name(t) for t in tickers)
    title = f"Financial Report: {names}"
    body: list = [("p", f"Prepared on: {date.today():%d/%m/%Y}")]
    source_line = ("p", "Source: SEC filings (10-K and 10-Q). All amounts in US dollars.")
    try:
        _plan = M.plan_for(tickers)
        if _plan.get("source") == "fallback":             # never hand over a thin report without saying so
            body.append(("note", "WARNING: the AI could not plan the metrics for this report (" + (_plan.get("note") or "model unavailable")[:200] +
                         "), so only five basic lines are shown. Generate the report again in a few minutes; this version is incomplete."))
    except Exception:
        pass
    infos, all_src, tables_for_llm, risk_by = {}, [], [], {}
    drivers_md: list[str] = []
    for t in tickers:
        b, infos[t] = _company_blocks(t, dfs, tickers)
        tables_for_llm.append(to_markdown(b))
        try:
            chk = _printed_check(t, dfs["10-K"])
            if chk:
                b = list(b) + [("note", "Check against the filing text: " + " ".join(chk))]
            if t in _PRINTED_NIM:
                b = list(b) + [("note", _PRINTED_NIM[t])]
        except Exception as e:
            model.log.warning("printed-ratio check skipped for %s: %s", t, e)
        overview, s1 = _filing_prose(t, "business", "Describe the business, main segments and what each does for")
        risks, s2 = _filing_prose(t, "risk", "Summarise the main risk factors, grouped by category, for")
        for i, blk in enumerate(b):                     # the executive summary already carries the takeaways
            if blk == ("h3", "Key takeaways"):
                del b[i:i + 2]
                break
        pos = 2 if len(b) > 1 and b[1][0] == "note" else 1      # after the heading (and the industry note)
        if overview:
            b[pos:pos] = [("h3", "Business overview (from the latest 10-K)")] + _prose_blocks(overview, "Business Overview")
        elif _AI_ERRORS:
            b.insert(pos, ("note", "Business overview and key risks could not be written because the AI model call failed "
                                   "(see the note at the top of this report)."))
        else:
            b.insert(pos, ("note", "Business overview and risks were skipped: the 10-K Items 1 / 1A are missing or too short in storage "
                                   "(re-ingest the filing in admin.py) - nothing was guessed."))
        b = list(b)
        try:
            dblocks = drivers.driver_blocks(t, _AI_ERRORS, tickers)
            b += dblocks
            drivers_md.append(f"## {_name(t)}\n" + to_markdown(dblocks))
        except Exception as e:
            model.log.warning("drivers section skipped for %s: %s", t, e)
        try:
            import findings
            fb = findings.blocks(t, _AI_ERRORS, tickers)
            b += fb
            drivers_md.append(f"## {_name(t)} what changed\n" + to_markdown(fb))
        except Exception as e:
            model.log.warning("findings section skipped for %s: %s", t, e)
        try:
            import industry
            kb = industry.kpi_blocks(t, _AI_ERRORS)
            b += kb
            drivers_md.append(f"## {_name(t)} industry KPIs\n" + to_markdown(kb))
        except Exception as e:
            model.log.warning("industry KPI section skipped for %s: %s", t, e)
        if (os.getenv("REPORT_CHANGES", "false") or "false").lower() == "true":
            try:
                import changes
                b += changes.change_blocks(t)
            except Exception as e:
                model.log.warning("changes section skipped for %s: %s", t, e)
        if risks:
            risk_by[t] = risks
            b += [("h3", "Key risks (from the latest 10-K, Item 1A)")] + _prose_blocks(risks, keep_notes=True)
        all_src += s1 + s2
        body += b
    if len(tickers) > 1:
        peer = _peer_blocks(tickers, dfs)
        body += peer
        tables_for_llm.append(to_markdown(peer))
    val_blocks = _valuation_blocks(tickers, dfs)
    val_md = to_markdown(val_blocks) if val_blocks else ""
    val_text = _valuation_insights(val_md[:9000]) if val_blocks else None
    val_log: list[str] = []
    if val_text:
        try:
            val_text, _inv_none, val_log = reviewer.review(val_text, None, val_md)
        except Exception as e:
            model.log.warning("valuation review skipped: %s", e)
        if val_text:
            val_blocks = val_blocks[:2] + [("h3", "Valuation insights (AI-written from the tables above)"), ("p", _scrub(val_text))] + \
                         ([("note", "Automatic review: " + "; ".join(val_log) + ". Figures in the tables are unaffected.")] if val_log else []) + val_blocks[2:]
    body += val_blocks
    fw_blocks, fw_md = ([], "")
    if (os.getenv("FRAMEWORKS", "on") or "on").lower() != "off":
        try:
            fw_blocks, fw_md = frameworks.blocks(tickers)
        except Exception as e:
            model.log.warning("analytical frameworks skipped: %s", e)
    if fw_blocks:
        fw_read = []
        for part in fw_md.split("## ")[1:]:
            nm_, *lines_ = part.strip().splitlines()
            if lines_:
                fw_read += [("p", f"**{nm_}**"), ("bullets", lines_)]
        body += [("h2", "Analytical frameworks")] + fw_read + fw_blocks
        tables_for_llm.append("ANALYTICAL FRAMEWORKS (computed by code from the filings):\n" + fw_md)
        together = _frameworks_ai(fw_md)
        if together:
            body += [("h3", "Reading the frameworks together")] + together
    leaders = _leaders_text(tickers, dfs) if len(tickers) > 1 else ""
    if leaders:
        tables_for_llm.append(leaders)
    if len(tickers) > 1 and _fye_line(tickers):
        tables_for_llm.append(_fye_line(tickers))
    mixed = M.mixed_note(tickers)
    if mixed:
        tables_for_llm.append("NOTE: " + mixed + " Do not rank them against each other on ratios that mean different things.")
    lb = _latest_block(tickers, dfs)
    if lb:
        tables_for_llm.insert(0, lb)
    comm = _commentary("\n".join(tables_for_llm)[:14000])
    risk_txt = "\n\n".join(f"=== RISK NOTES FOR {_name(t).upper()} ONLY ===\n{risk_by[t][:3500]}" for t in tickers if t in risk_by)
    inv = _investment_view("\n".join(tables_for_llm)[:12000], risk_txt)
    cases_ai = _cases_ai(tickers, dfs, "\n".join(tables_for_llm)[:14000], risk_txt, "\n".join(drivers_md)) if inv else {}
    review_note: list = []
    n_period = 0
    guard_log: list = []
    n_claim = 0
    if comm:
        comm, d = _period_guard(comm, lb, guard_log)
        n_period += d
        comm, d = _check_comparisons(comm, guard_log)
        n_claim += d
    if inv:
        fixed = []
        for b_ in inv:
            if b_[0] == "p" and isinstance(b_[1], str):
                txt, d = _period_guard(b_[1], lb, guard_log)
                n_period += d
                txt, d = _check_comparisons(txt, guard_log)
                n_claim += d
                if txt.strip():
                    fixed.append((b_[0], txt))
            elif b_[0] == "bullets":
                keep = []
                for x in b_[1]:
                    txt, d = _period_guard(x, lb, guard_log)
                    n_period += d
                    txt, d = _check_comparisons(txt, guard_log)
                    n_claim += d
                    txt = _tidy_bullet(txt)
                    if txt.strip():
                        keep.append(txt)
                if keep:
                    fixed.append(("bullets", keep))
            else:
                fixed.append(b_)
        inv = _cap_bullets(fixed)
    for g in guard_log:
        model.log.info("period guard removed: %s", g)
    try:
        comm, inv, rlog = reviewer.review(comm, inv, "\n".join(tables_for_llm))
        if n_period:
            rlog = list(rlog or []) + [f"removed {n_period} statement(s) that put a figure under the wrong period"]
        if n_claim:
            rlog = list(rlog or []) + [f"removed {n_claim} comparison(s) that contradicted the figures"]
        if rlog:
            review_note = [("note", "Automatic review: " + "; ".join(rlog) + ". Figures in the tables are unaffected.")]
        if inv:
            inv = _drop_empty_heads(inv)
            inv = _bear_fallback(inv, tickers, dfs, cases_ai)
    except Exception as e:
        model.log.warning("reviewer skipped: %s", e)
    summary: list = []
    for t in tickers:
        pts = _takeaways("", infos[t]["annual"], infos[t]["quarterly"])
        if pts:
            summary += [("p", f"**Company name: {_name(t)}**"), ("bullets", pts)]
    ai_note: list = []
    if _AI_ERRORS:
        ai_note = [("note", "WARNING: the AI-written parts of this report (commentary, business overview, key risks, investment "
                            "considerations) are missing or incomplete because the language model failed: "
                            f"{_AI_ERRORS[0]}. All numbers, scorecards and tables are unaffected. Check the model provider's "
                            "credit / rate limits and the terminal log, then generate the report again.")]
    head: list = [("h1", title), body[0], source_line, *ai_note, *_key_metrics(tickers, infos), ("h2", "Executive summary"), *(summary or [("bullets", ["No figures available."])])]
    if mixed:
        head.append(("note", mixed))
    if comm:
        head += [("h3", "Performance review")] + _review_blocks(_scrub(comm))
    for t in tickers:
        pts = _multi_year(t, infos[t]["annual"])
        if pts:
            if not any(b_[0] == "h3" and b_[1] == "Multi-year view" for b_ in head):
                head.append(("h3", "Multi-year view"))
            head += [("p", f"**{_name(t)}**"), ("bullets", pts)]
    head += review_note
    invest_blocks: list = ([("h2", "Investment considerations (fundamentals only, not personalised advice)")] + inv) if inv else []
    sources = _sources(tickers)
    tail: list = invest_blocks + [("h2", "Sources"), ("bullets", sources or ["(none)"]), ("note", DISCLAIMER)]
    last = max((i for i, b_ in enumerate(body) if b_[0] == "note" and b_[1].startswith("Coverage note:")), default=None)
    body = [b_ for i, b_ in enumerate(body) if not (b_[0] == "note" and b_[1].startswith("Coverage note:") and i != last)]
    blocks = head + body[1:] + tail

    reports_dir = model.DATA_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", "_".join(tickers)) + f"_{date.today():%Y%m%d}"
    try:
        chs = charts.report_charts(tickers, reports_dir)
        notes = _chart_notes(chs)
    except Exception as e:
        model.log.warning("static charts skipped: %s", e)
        chs, notes = [], []
    imgs = [(c["path"], c["caption"]) for c in chs]
    chart_blocks: list = []
    for c, note in zip(chs, notes):
        chart_blocks.append(("img", c["path"], c["caption"]))
        if note:
            chart_blocks.append(("p", note))
    try:
        path = to_docx(head + chart_blocks + body[1:] + tail, reports_dir / f"{stem}.docx", imgs, title)
    except Exception as e:
        model.log.warning("docx failed: %s", e)
        path = None
    try:
        figs = charts.plotly_report_figs(tickers)
    except Exception as e:
        model.log.warning("report charts skipped: %s", e)
        figs = []
    return {"markdown": to_markdown(blocks), "charts": figs, "file": path, "sources": sources + all_src, "infos": infos}

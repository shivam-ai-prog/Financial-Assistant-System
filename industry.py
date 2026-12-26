"""
industry.py - industry-specific KPIs that live in the filing text (comparable sales, cloud growth, segment margins,
net interest margin, data-centre revenue, ...), chosen by the AI and verified by code.

The AI is told the company's SEC industry (SIC description) and asked which operating KPIs matter for that industry,
then reads the MD&A / Business text and reports the ones the filing actually states. Every item must carry exact
sentences copied from the filing; drivers.verify() drops anything whose quote is not in the text, whose numbers are
not in the quote, or whose wording is not supported by it. One AI call per company and form. Switch: INDUSTRY_KPIS=off.
"""
from __future__ import annotations

import os

import drivers
import intents
import metrics as M
import model

MAX_ITEMS = 8

_PROMPT = (
    "You are an equity analyst. The company is {name}, SEC industry: {industry}. First decide which operating KPIs "
    "investors in THIS industry watch (for example comparable sales and traffic for retailers, cloud and subscription "
    "growth for software, data-centre revenue for chips, net interest margin and credit quality for banks, "
    "same-store or occupancy figures for real estate). Then report up to {n} of those KPIs that the CONTEXT below "
    "actually states for {period}. Prefer KPIs that are NOT ordinary income-statement lines. Segment results and "
    "company-defined metrics count.\n"
    "Return ONLY a JSON list. Each item: "
    '{{"metric": "KPI name as the filing words it", '
    '"explanation": "one plain sentence, 30 words max, giving the KPI figure and what it says", '
    '"evidence": ["exact sentence copied word for word from the CONTEXT", "optional second exact sentence"]}}.\n'
    "Rules: use only numbers and facts that appear in the evidence; never calculate or estimate; never include a KPI "
    "the CONTEXT does not state; copy each evidence sentence completely; if nothing qualifies return [].\n\n"
    "CONTEXT:\n{context}\n\nJSON:"
)

_QUERIES = [
    "key performance indicators operating metrics {name}",
    "segment results net sales operating income by segment {name}",
    "comparable sales same-store growth volume price mix {name}",
    "customers subscribers users cloud data center backlog bookings margin {name}",
    "{industry} key ratios rates balances capital liquidity credit quality inventory capacity {name}",
]


def _context(t: str, form: str) -> str:
    name = model.company_name(t)
    industry = M.industry(t).get("desc") or ""
    prof = intents.profile_from_names(["performance"])
    lists, seen = [], set()
    for q in _QUERIES:
        hits, info = model.retrieve_ex(q.format(name=name, industry=industry), t, [form], top_n=max(3, prof.top_n // 2), profile=prof)
        hits = [h for h in (hits or []) if h[0].get("content") not in seen]
        seen.update(h[0].get("content") for h in hits)
        if hits and not info.get("relaxed"):
            lists.append(hits)
    if not lists:
        return ""
    ctx, _ = model.build_context(lists, max_chars=int(prof.context_chars * 2.5), interleave=True)
    return ctx or ""


def kpis_for(t: str, form: str) -> tuple[list[dict], str | None]:
    ctx = _context(t, form)
    if not ctx:
        return [], None
    ind = M.industry(t)
    industry = (ind.get("desc") or "not stated") + (f" (SIC {ind['sic']})" if ind.get("sic") else "")
    prompt = _PROMPT.format(name=model.company_name(t), industry=industry, n=MAX_ITEMS,
                            period=drivers._period(t, form), context=ctx)
    try:
        raw = drivers._ask(prompt)
    except Exception as e:
        model.log.warning("industry KPIs failed for %s %s: %s", t, form, e)
        return [], f"industry KPIs for {t} ({form}): {e}"
    rej: list = []
    items = drivers.verify(drivers.parse_items(raw), ctx, rej)
    for r in rej:
        model.log.info("industry KPI rejected (%s %s): %s", t, form, r)
    return items[:MAX_ITEMS], None


def kpi_blocks(t: str, errors: list[str]) -> list:
    if (os.getenv("INDUSTRY_KPIS", "on") or "on").lower() == "off":
        return []
    out: list = []
    for form, title in (("10-K", "Annual"), ("10-Q", "Latest quarter")):
        items, err = kpis_for(t, form)
        if err:
            errors.append(err)
        if items:
            out += [("p", f"**{title}**"),
                    ("bullets", [f"**{i['metric']}:** {i['statement']} ({drivers._label(t, form)})" for i in items])]
    if not out:
        return []
    ind = M.industry(t)
    head = f"Industry KPIs ({ind['desc']})" if ind.get("desc") else "Industry KPIs"
    return [("h3", head)] + out + [("note", "The AI chose these KPIs as the ones that matter for this industry and "
            "took them from the filing. Each statement was checked against the filing text: its supporting sentence "
            "must exist there and its figures must come from it. KPIs the filing does not state are not shown.")]

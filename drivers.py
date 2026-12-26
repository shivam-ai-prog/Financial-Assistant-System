"""
drivers.py - "why did the numbers move?" from the MD&A (10-K Item 7 / 10-Q Item 2), written by the LLM and grounded.

The LLM writes the explanation in its own words, but must back every sentence with EVIDENCE: 1-2 exact sentences copied
from the retrieved MD&A. Code then checks, before anything is shown:
  1. every evidence quote really occurs in the retrieved text (whitespace / case / quote-mark insensitive),
  2. every number in the explanation also occurs in its evidence (no invented or recalculated figures),
  3. most of the explanation's content words occur in its evidence (it may paraphrase, but not add new claims).
Anything that fails is dropped. If nothing survives, the report says so instead of guessing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import intents
import model

MAX_ITEMS = 6
MAX_MOVERS = 6
MIN_QUOTE = 25        # each evidence sentence
MIN_TOTAL = 40        # all evidence together

_PROMPT = (
    "You are an equity analyst reading the Management's Discussion and Analysis of an SEC filing. Write up to {n} short "
    "explanations of WHY the figures listed under MOVERS changed (which segment or product, price or volume, rates, "
    "cost changes, one-off items), using this industry's own terms; start with the MOVERS the CONTEXT explains, then other "
    "major changes it explains (revenue, profit, cash flow); include segment-level reasons when the text gives them. {movers}Explain ONLY the most recent period covered by this filing ({period}) "
    "compared with the period before it; ignore comparisons between older years. "
    "Write them in your own words, one plain sentence each, 30 words max.\n"
    "Return ONLY a JSON list, no other text. Each item: "
    '{{"metric": "the name of the mover or line it explains", '
    '"explanation": "your sentence", '
    '"evidence": ["S12", "S13"]}}.\n'
    "Rules: every explanation must be fully supported by its evidence sentences; use only facts and numbers that appear "
    "in the evidence; never add numbers up or recalculate; never add a cause the CONTEXT does not state; skip anything "
    "that only repeats a figure without a reason, and never write an item that says no reason is given; if the CONTEXT gives no reasons return []; never include an item for something the CONTEXT does not discuss. "
    "The CONTEXT is split into numbered sentences. Each evidence entry is the number of a sentence that states the reason (for example \"S12\"); "
    "cite one to three sentences, never copy text.\n\nCONTEXT:\n{context}\n\nJSON:"
)


def _norm(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip().lower()


def _squash(t: str) -> str:
    """Letters and digits only, so spacing, table bars, bullets and punctuation never decide whether a quote matches."""
    return re.sub(r"[^a-z0-9]+", "", _norm(t))


_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\u201c\"'])|\n+")
_ABBREV = re.compile(r"(?:\b[A-Z]\.|\bU\.S\.|\bInc\.|\bCorp\.|\bCo\.|\bLtd\.|\bNo\.|\bvs\.|\bapprox\.)$")


def sentences(text: str) -> list[str]:
    """The text cut into sentences by its structure (sentence ends and line breaks, not by comparing anything). The sentence number is its id."""
    out: list[str] = []
    for piece in _SPLIT.split(text or ""):
        p = re.sub(r"\s+", " ", piece or "").strip()
        if not p:
            continue
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + p                                         # "U.S." or "Inc." is not the end of a sentence
        else:
            out.append(p)
    return [p for p in out if len(p) >= 20]


def numbered(sents: list[str], start: int = 1) -> str:
    return "\n".join(f"[S{n}] {x}" for n, x in enumerate(sents, start))


def _ids(evidence, n_sents: int) -> list[int]:
    """The sentence numbers the model cited ('S12', '[S12]', 12), valid ones only, in order, no repeats."""
    out: list[int] = []
    for e in ([evidence] if isinstance(evidence, (str, int)) else evidence or []):
        m = re.fullmatch(r"\s*\[?S?(\d+)\]?\s*", str(e), re.I)
        if m and 1 <= int(m.group(1)) <= n_sents and int(m.group(1)) not in out:
            out.append(int(m.group(1)))
    return out


_NUM_TOKEN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(billion|million|bn\b|%|percent|percentage)?", re.I)


def _tokens(t: str) -> list[tuple[float, int, str | None]]:
    out = []
    for m in _NUM_TOKEN.finditer(t):
        raw = m.group(1).rstrip(",")
        if not raw:
            continue
        dec = len(raw.split(".")[1]) if "." in raw else 0
        unit = (m.group(2) or "").lower()
        unit = "billion" if unit in ("billion", "bn") else "million" if unit == "million" else "pct" if unit else None
        out.append((float(raw.replace(",", "")), dec, unit))
    return out


def _unsupported_numbers(text: str, evidence: str) -> list[str]:
    """Numbers in `text` that the evidence does not contain. Rounding and unit changes are fine ($34.6 billion for
    34,639 million; 10.8 for 10,848); a figure that is not in the evidence at all (a recalculated one) is not."""
    cands: list[float] = []
    for v, _, unit in _tokens(evidence):
        cands.append(v)
        if unit == "billion":
            cands.append(v * 1000)
    bad = []
    for v, dec, unit in _tokens(text):
        if unit is None and dec == 0 and 1900 <= v <= 2100:
            continue                                                  # a calendar or fiscal year is a label, not a figure
        scale = 1000.0 if unit == "billion" else 1.0
        base, tol = v * scale, 0.5 * 10 ** (-dec) * scale
        if not any(abs(c - base) <= tol + 1e-9 for c in cands):
            bad.append(f"{v:g}")
    return bad


def parse_items(raw: str) -> list[dict]:
    """Pull the JSON list out of the model's reply (tolerates code fences and surrounding text)."""
    if not raw:
        return []
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except Exception:
        return []
    return [d for d in data if isinstance(d, dict)]


_JPROMPT = (
    "You are a meticulous fact checker. The SOURCE below is numbered. Each ITEM gives a text and the source ids it cites as its evidence.\n"
    "For every ITEM: (1) split its text into atomic claims (one cause, effect, number, comparison or direction each); (2) decide a verdict "
    "for each claim from the SOURCE:\n"
    '  "entailed": the cited sentences state it, or it follows directly from them (paraphrase is fine);\n'
    '  "not_stated": the cited sentences do not say it, even if it sounds plausible or other sentences hint at it;\n'
    '  "contradicted": a sentence anywhere in the SOURCE says the opposite (put its id in contradicted_by). Check the WHOLE source for '
    "contradictions, not only the cited ids.\n"
    'Return ONLY JSON: [{{"id": "0", "claims": [{{"claim": "...", "verdict": "entailed" or "not_stated" or "contradicted", '
    '"contradicted_by": ["S7"]}}]}}]. Judge every item and every claim.\n\nSOURCE:\n{source}\n\nITEMS:\n{items}\n\nJSON:'
)


_CJPROMPT = (
    "You are a meticulous fact checker. The SOURCE below is numbered. Each ITEM gives a statement and the source ids it cites.\n"
    "{context}"
    "For every ITEM decide whether the cited sentences state it (paraphrase is fine) and whether any sentence in the SOURCE says the "
    "opposite. Answer with ONE JSON object that has one entry per item id: the value is \"ok\" when the statement is fully supported, "
    "otherwise \"not_stated: <under 12 words>\" or \"contradicted: <under 12 words>\". Example: {{\"0\": \"ok\", \"1\": \"not_stated: "
    "the sentence gives no number\"}}. Include every item id.\n\nSOURCE:\n{source}\n\nITEMS:\n{items}\n\nJSON:"
)
JUDGE_BATCH = int(os.getenv("DRIVERS_JUDGE_BATCH") or 25)   # compact mode: items per request


def _read_verdicts(raw: str) -> dict[str, str]:
    """{item id: verdict text} from the reply; a reply cut off part-way still yields every complete entry."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if isinstance(v, (str, bool))}
        except Exception:
            pass
    return {k: v for k, v in re.findall(r'"(\w+)"\s*:\s*"((?:[^"\\]|\\.)*)"', raw or "")}


def _judge_compact(source: dict[str, str], items: list[tuple[str, str, list[str]]], errors: list | None = None,
                   context: str = "") -> dict[str, str | None]:
    """Cheap fact check for short statements: one verdict per item, in small batches. Fails closed: an item the reply gives no verdict
    for is asked about once more, and if it is still missing (or the request fails) it counts as unconfirmed."""
    out: dict[str, str | None] = {}
    src = "\n".join(f"[{k}] {v}" for k, v in source.items())
    ctx = (context.strip() + "\n") if context.strip() else ""

    def run(part):
        its = "\n\n".join(f"ITEM {i}\nTEXT: {text}\nCITES: {', '.join(c) or '(none)'}" for i, text, c in part)
        try:
            raw = _ask(_CJPROMPT.format(context=ctx, source=src, items=its))
        except Exception as e:
            model.log.warning("fact check unavailable: %s", e)
            if errors is not None:
                errors.append(f"fact check failed: {type(e).__name__}: {str(e)[:120]}")
            return None, ""
        return _read_verdicts(raw), raw

    for b in range(0, len(items), JUDGE_BATCH):
        part = items[b:b + JUDGE_BATCH]
        got, raw = run(part)
        if got is None:
            out.update({i: "fact check unavailable" for i, _, _ in part})
            continue
        missing = [x for x in part if x[0] not in got]
        if missing:
            model.log.info("fact check: no verdict for %d of %d items; asking again. Reply began %r ... ended %r",
                           len(missing), len(part), (raw or "")[:120], (raw or "")[-120:])
            again, _ = run(missing)
            got.update(again or {})
        for i, _, _ in part:
            v = (got.get(i) or "").strip()
            if not v:
                out[i] = "not confirmed by the fact check"
            elif v.lower().startswith(("ok", "entailed", "true", "supported")):
                out[i] = None
            else:
                out[i] = v[:120]
    unsure = sum(1 for v in out.values() if v in ("not confirmed by the fact check", "fact check unavailable"))
    if unsure and errors is not None:
        errors.append(f"the fact check could not confirm or reject {unsure} items")
    return out


def _judge_on() -> bool:
    return (os.getenv("DRIVERS_JUDGE") or "on").strip().lower() not in ("off", "0", "false", "no")


def _judge(source: dict[str, str], items: list[tuple[str, str, list[str]]], errors: list | None = None) -> dict[str, str | None]:
    """Semantic, claim-level verification by the AI, one request for all items. `source` is {id: sentence}; each item is
    (id, text, cited source ids). -> {id: None when every claim is entailed, else why not}. Fails closed: a claim the checker did
    not confirm, a contradiction, or a failed check all mean the text is not shown."""
    if not items:
        return {}
    src = "\n".join(f"[{k}] {v}" for k, v in source.items())
    its = "\n\n".join(f"ITEM {i}\nTEXT: {text}\nCITES: {', '.join(c) or '(none)'}" for i, text, c in items)
    try:
        raw = _ask(_JPROMPT.format(source=src, items=its))
    except Exception as e:
        model.log.warning("fact check unavailable: %s", e)
        if errors is not None:
            errors.append(f"fact check failed: {type(e).__name__}: {str(e)[:120]}")
        return {i: "fact check unavailable" for i, _, _ in items}
    m = re.search(r"\[.*\]", raw or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else []
    except Exception:
        data = []
    said = {str(d.get("id")): d for d in data if isinstance(d, dict)}
    out: dict[str, str | None] = {}
    for i, _, _ in items:
        claims = [c for c in (said.get(i) or {}).get("claims") or [] if isinstance(c, dict)]
        bad = next((c for c in claims if str(c.get("verdict", "")).strip().lower() != "entailed"), None)
        if not claims:
            out[i] = "not confirmed by the fact check"
        elif bad is None:
            out[i] = None
        else:
            why = f"{str(bad.get('verdict', 'not confirmed')).strip().lower()}: {str(bad.get('claim', ''))[:100]}"
            if str(bad.get("verdict", "")).strip().lower() == "contradicted":
                other = " / ".join(source.get(str(k), "")[:100] for k in bad.get("contradicted_by") or [] if str(k) in source)
                why += f" (the source says: {other})" if other else ""
            out[i] = why
    return out


JUDGE_WHOLE = 60000       # a source up to this many characters goes to the fact checker whole (contradictions are looked for everywhere in it)
JUDGE_WINDOW = 4          # a larger source: the cited sentences and this many neighbours on each side (keeps a huge filing to one small request)


def _judge_source(sents: list[str], cands: list[dict]) -> dict[str, str]:
    if sum(len(x) for x in sents) <= JUDGE_WHOLE:
        return {f"S{n}": x for n, x in enumerate(sents, 1)}
    keep: set[int] = set()
    for c in cands:
        for i in c["_ids"]:
            keep.update(range(max(1, i - JUDGE_WINDOW), min(len(sents), i + JUDGE_WINDOW) + 1))
    return {f"S{n}": sents[n - 1] for n in sorted(keep)}


def judge_candidates(cands: list[dict], sents: list[str], rejected: list | None = None, errors: list | None = None,
                     compact: bool = False) -> list[dict]:
    """One fact-check request for all candidates (from one or several pieces of the same filing); sentence ids are global to `sents`."""
    if not cands:
        return cands
    fn = _judge_compact if compact else _judge
    verdict = fn(_judge_source(sents, cands), [(str(n), c["statement"], [f"S{i}" for i in c["_ids"]]) for n, c in enumerate(cands)], errors)
    out = []
    for n, c in enumerate(cands):
        if verdict.get(str(n)):
            if rejected is not None:
                rejected.append(f"fact check, {verdict[str(n)]}: {c['statement'][:70]}")
        else:
            out.append(c)
    return out


def verify(items: list[dict], sents: list[str], rejected: list | None = None, limit: int | None = None,
           judge: bool | None = None, errors: list | None = None, keep_ids: bool = False, compact: bool = False) -> list[dict]:
    """Keep only explanations that the filing text supports. `sents` are the numbered sentences of the text the model read; the model cites
    sentence numbers, so every piece of evidence is the filing's own sentence. Code resolves the citations and checks every number against
    its evidence exactly; then the AI verifies each explanation claim by claim - entailed by the cited sentences, not stated, or
    contradicted anywhere in the text (DRIVERS_JUDGE=off skips that step). Reasons for every rejection go to `rejected` (for the log)."""
    cands, seen = [], set()

    def no(why: str, text: str) -> None:
        if rejected is not None:
            rejected.append(f"{why}: {text[:70]}")

    for it in items:
        text = str(it.get("explanation") or it.get("statement") or "").strip()
        ids = _ids(it.get("evidence") or it.get("quote") or [], len(sents))
        if not text or not ids:
            no("no valid evidence cited", text)
            continue
        ev = [sents[i - 1] for i in ids]
        if sum(len(e) for e in ev) < MIN_TOTAL:
            no("evidence too short", text)
            continue
        extra = _unsupported_numbers(text, " ".join(ev))
        if extra:
            no(f"numbers {extra} not in the evidence", text)
            continue
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        cands.append({"metric": str(it.get("metric", "other")), "statement": text.rstrip(".") + ".", "evidence": ev, "_ids": ids})
    if (_judge_on() if judge is None else judge) and cands:
        cands = judge_candidates(cands, sents, rejected, errors, compact)
    if not keep_ids:
        for c in cands:
            c.pop("_ids", None)
    return cands[:(limit or MAX_ITEMS)]


def movers(t: str, form: str, group: list[str] | None = None) -> list[tuple[str, str]]:
    """The planned core lines that moved most in the latest period versus a year earlier (annual: the prior year; quarterly: the
    same quarter a year before), as [(label, 'from X to Y')]. Found by code from the metrics engine, so the explanations are
    aimed at what actually changed for THIS company in ITS sector. [] when nothing is computed."""
    try:
        import metrics as M
        df = M.table(form, sorted(group) if group else [t])      # the report's own plan: never a separate plan for one company
        if df.empty:
            return []
        sub = df[df["ticker"] == t].reset_index(drop=True)
        back = 1 if form == "10-K" else 4
        if len(sub) <= back:
            return []
        new, old = sub.iloc[-1], sub.iloc[-1 - back]
        scored = []
        for k in M.METRICS:
            if k.endswith(("_growth", "_qoq")) or k in M.VALUATION or M.TIER.get(k, 2) > 1 or M.KINDS.get(k) in ("count", "days"):
                continue
            a, b = old.get(k), new.get(k)
            if a is None or b is None or a != a or b != b:
                continue
            kind = M.KINDS[k]
            score = abs(b - a) if kind == "pct" else (abs(b - a) / abs(a) * 100 if a else 0)
            if score > 0:
                scored.append((score, k, M.fmt(a, kind), M.fmt(b, kind)))
        scored.sort(reverse=True)
        return [(M.LABELS[k], f"{x} to {y}") for _, k, x, y in scored[:MAX_MOVERS]]
    except Exception as e:
        model.log.info("movers skipped for %s %s: %s", t, form, e)
        return []


def _context(t: str, form: str, topics: list[str] | None = None) -> tuple[str, bool]:
    """MD&A text for one company and form: one search for the general discussion plus one per mover, merged. -> (context, found)."""
    name = model.company_name(t)
    prof = intents.profile_from_names(["performance"])
    queries = [f"management discussion why revenue operating income net income changed {name}"]
    queries += [f"{name} {x} changed compared with prior period reasons discussion" for x in (topics or [])]
    lists, seen = [], set()
    for i, q in enumerate(queries):
        hits, info = model.retrieve_ex(q, t, [form], top_n=prof.top_n if i == 0 else max(3, prof.top_n // 2), profile=prof)
        hits = [h for h in (hits or []) if h[0].get("content") not in seen]                # one chunk once, however many searches found it
        seen.update(h[0].get("content") for h in hits)
        if hits and not info.get("relaxed"):
            lists.append(hits)
    if not lists:
        return "", False
    context, _ = model.build_context(lists, max_chars=int(prof.context_chars * (1.6 if len(lists) > 1 else 1)), interleave=True)
    return context, bool(context)


def _period(t: str, form: str) -> str:
    fl = [f for f in model.list_filings() if f["ticker"] == t and f["form_type"] == form]
    if not fl:
        return "the latest period"
    f = max(fl, key=lambda x: str(x.get("period_end") or ""))
    if form == "10-K":
        return f"fiscal year {f.get('fiscal_year')}, ended {f.get('period_end')}, versus the prior year"
    return f"the quarter ended {f.get('period_end')}, versus the same quarter a year earlier"


def _llm(use_dedicated: bool = True):
    """The model that writes the explanations. Set DRIVERS_MODEL in .env to give this job its own model (any
    OpenRouter model id); leave it empty to use the main answer model. DRIVERS_MAX_TOKENS sets its output budget."""
    name = (os.getenv("DRIVERS_MODEL") or "").strip()
    if not name or not use_dedicated:
        return model.get_llm()
    import llm_provider
    cfg = llm_provider.resolve(name)
    if not cfg:
        return model.get_llm()
    return model.LLMClient(max_tokens=int(os.getenv("DRIVERS_MAX_TOKENS", "3000")), **cfg)


def _ask(prompt: str) -> str:
    """Ask the dedicated drivers model; if it fails (wrong id, outage, rate limit) fall back to the main model once."""
    if (os.getenv("DRIVERS_MODEL") or "").strip():
        try:
            return _llm().chat(prompt, use_calculator=False)
        except Exception as e:
            model.log.warning("drivers model %s failed (%s) - using the main model", os.getenv("DRIVERS_MODEL"), e)
    return _llm(use_dedicated=False).chat(prompt, use_calculator=False)


def drivers_for(t: str, form: str, group: list[str] | None = None) -> tuple[list[dict], str | None]:
    """Verified reasons for one filing type. Returns (items, error). error is set only when the model call failed."""
    mv = movers(t, form, group)
    context, found = _context(t, form, [m[0] for m in mv])
    if not found:
        return [], None
    mtxt = ("MOVERS (computed from the filings; latest period versus a year earlier): " + "; ".join(f"{a}: {b}" for a, b in mv) + ". ") if mv else ""
    try:
        sents = sentences(context)
        raw = _ask(_PROMPT.format(n=MAX_ITEMS, period=_period(t, form), movers=mtxt, context=numbered(sents)))
    except Exception as e:  # shown to the reader by report.py, never silent
        model.log.warning("drivers (%s/%s) skipped: %s", t, form, e)
        return [], f"{type(e).__name__}: {str(e)[:160]}"
    cand = parse_items(raw)
    rejected: list = []
    kept = verify(cand, sents, rejected)
    model.log.info("drivers %s %s: model proposed %d, %d passed the checks", t, form, len(cand), len(kept))
    for r in rejected:
        model.log.info("drivers %s %s rejected -> %s", t, form, r)
    return kept, None


def _label(t: str, form: str) -> str:
    fl = [f for f in model.list_filings() if f["ticker"] == t and f["form_type"] == form]
    if not fl:
        return form
    f = max(fl, key=lambda x: str(x.get("period_end") or ""))
    return f"{form}, period ended {f.get('period_end')}"


def driver_blocks(t: str, errors: list[str], group: list[str] | None = None) -> list:
    """Report blocks for one company: reasons from the latest 10-K and the latest 10-Q."""
    blocks: list = []
    for form, title in (("10-K", "annual"), ("10-Q", "latest quarter")):
        items, err = drivers_for(t, form, group)
        if err:
            errors.append(err)
        if items:
            blocks.append(("p", f"**{title.capitalize()}**"))
            blocks.append(("bullets", [f"{i['statement']} ({_label(t, form)}, MD&A)" for i in items]))
    if blocks:
        blocks = [("h3", "What drove the change (management's explanation, from the MD&A)")] + blocks + [
            ("note", "Explanations are written by the AI from management's discussion in the filing. Each one was checked "
                     "against the filing text before it is shown: its supporting sentences must exist in the filing, and "
                     "its numbers and key terms must come from them.")]
    elif not errors:
        blocks = [("note", "No explanation of the changes could be taken from the stored MD&A sections, so none is given.")]
    return blocks


# ══ Question-aware drivers: why did ONE metric change? (added) ═══════════════════════════════════════════════════
# Code supplies the figures and the filing text; the AI reads the MD&A, chooses the passages, explains and writes the analysis;
# code verifies every sentence (quotes exist in the filing, numbers and names come from the cited text) before anything is shown.
MAX_CHUNK = int(os.getenv("DRIVERS_CHUNK_CHARS") or 100000)   # characters per AI call; a normal MD&A (40-60k) is read whole, in one call; a bank's (~480k) in five
METRIC_REASONS = 12       # reasons kept per filing
REASON_WORDS = 60
_VER = "|v5"
_MCACHE_DDL = ("CREATE TABLE IF NOT EXISTS metric_drivers(accession TEXT, key TEXT, cmp TEXT, payload TEXT, "
               "PRIMARY KEY(accession, key, cmp))")

_MPROMPT = (
    "You are a senior equity analyst reading the Management's Discussion and Analysis of an SEC filing. "
    "Explain WHY this figure changed: {what}\n"
    "FIGURES (computed by the program, do not recalculate):\n{figs}\n"
    "Read the whole MD&A yourself and choose every passage that explains this metric: the metric itself and its building blocks "
    "(revenue, costs, segments, products, geographies, price, volume, mix, rates, acquisitions, restructuring, one-off items) as management "
    "describes them. Write up to {n} explanations, each one or two sentences (up to {words} words), as specific as the text allows "
    "(name the segment, product, cost line or event), in this industry's own terms. Cover different causes and do not repeat one. "
    "Use only the most recent period of the filing ({period}). {extra}\n"
    'Return ONLY a JSON list. Each item: {{"metric": "{label}", "basis": "sequential" or "year-over-year" or "both", '
    '"explanation": "your sentences", "evidence": ["S12", "S13"]}}.\n'
    "basis says which comparison the reason explains: sequential (versus the previous {unit}), year-over-year (versus the same {unit} a year earlier) "
    "or both. Include the sequential reasons the MD&A gives, not only the year-over-year ones.\n"
    "Rules: every explanation must be fully supported by its evidence sentences; every product, segment or company name you use "
    "must appear in the evidence; use only facts and numbers that appear in the evidence; never add numbers up or recalculate; "
    "never add a cause the MD&A does not state; if the MD&A gives no reason for this metric return []. The MD&A is split into numbered "
    "sentences; each evidence entry is the number of a sentence that states the reason (for example \"S12\"); cite one to three, never copy "
    "text.\n\nMD&A:\n{context}\n\nJSON:"
)


def _unit(ch: dict) -> str:
    return "fiscal year" if ch.get("basis") == "10-K" else "quarter"


def _comp_lines(comps: list[dict]) -> list[str]:
    return [f"building block - {c['label']} {c['period']}: {c['text']}; " + "; ".join(f"vs {x['vs']} ({x['period']}): {x['text']}" for x in c["comparisons"])
            for c in comps]


def _cmp_text(ch: dict) -> tuple[str, str]:
    """(what to explain, the figures) for the prompt, built from metric_change() and its building blocks."""
    figs = [f"{ch['label']} {ch['period']}: {ch['text']}"]
    for c in ch["comparisons"]:
        figs.append(f"vs {c['vs']} ({c['period']}): change {c['text']}")
    figs += _comp_lines(ch.get("components") or [])
    what = (f"{ch['label']} in the period ending {ch['period']}, compared with "
            + ("the previous fiscal year." if ch.get("basis") == "10-K" else "the previous quarter and with the year earlier."))
    return what, "\n".join(figs)


def _by_date(filings: list[dict], period: str, tol: int = 12) -> dict | None:
    """The filing whose period end is within `tol` days of the end of month `period` (YYYY-MM): fiscal calendars differ by company."""
    import calendar
    from datetime import date
    try:
        y, m = int(period[:4]), int(period[5:7])
        target = date(y, m, calendar.monthrange(y, m)[1])
    except Exception:
        return None
    best, gap = None, tol + 1
    for f in filings or []:
        try:
            d = abs((date.fromisoformat(str(f.get("period_end"))[:10]) - target).days)
        except Exception:
            continue
        if d < gap:
            best, gap = f, d
    return best


def _by_fy(filings: list[dict], period: str) -> dict | None:
    return next((f for f in filings or [] if f"FY{f.get('fiscal_year')}" == period), None)


def _find(t: str, basis: str, period: str) -> tuple[dict | None, bool]:
    """(filing, is_annual_for_a_quarter). A fourth quarter has no 10-Q: its figures come from the 10-K, so that MD&A is used."""
    if basis == "10-K":
        return _by_fy(model.list_filings(t, "10-K"), period), False
    f = _by_date(model.list_filings(t, "10-Q"), period)
    if f:
        return f, False
    f = _by_date(model.list_filings(t, "10-K"), period)
    return f, bool(f)


def _components(t: str, key: str, basis: str, period: str, df, expr: str) -> list[dict]:
    """The planned metrics a ratio or derived metric is built from (found in its formula), with their own changes: the building blocks."""
    import metrics as M
    names: list[str] = []
    for n in re.findall(r"(?<![A-Za-z0-9_])[a-z][a-z0-9_]*(?![A-Za-z0-9_])", expr or ""):
        if n in M.LABELS and n != key and not n.endswith(("_growth", "_qoq")) and n not in names:
            names.append(n)
    out = []
    for n in names[:4]:
        c = M.metric_change(t, n, basis, period, df=df)
        if "error" not in c:
            out.append(c)
    return out


def _explain_metric(t: str, filing: dict, ch: dict, expr: str = "", extra: str = "") -> tuple[list[dict], str | None]:
    """Verified reasons for one metric in one filing. -> (items with filing/period, error). Cached per filing + metric."""
    acc, key = filing["accession_no"], ch["key"]
    hit = _cached(acc, key, ch["period"] + _VER)
    if hit:                                   # an empty result is never trusted from the cache (it may have been a failed call)
        return hit, None
    text = _mda_text(acc)
    if len(text) < 1500:
        return [], None
    what, figs = _cmp_text(ch)
    unit = _unit(ch)
    kept: list = []
    errs: list = []
    allsents: list[str] = []                   # sentence ids run through the whole MD&A, so every piece can be fact-checked in one request
    cands: list[dict] = []
    for part in _chunks(text):
        try:
            sents = sentences(part)
            start = len(allsents) + 1
            allsents += sents
            raw = _ask(_MPROMPT.format(what=what, figs=figs, n=METRIC_REASONS, words=REASON_WORDS, label=ch["label"], context=numbered(sents, start), unit=unit,
                                       extra=extra, period=f"the {unit} ended {filing.get('period_end')}"))
        except Exception as e:
            model.log.warning("metric_drivers (%s %s) skipped: %s", t, key, e)
            return [], f"{type(e).__name__}: {str(e)[:160]}"
        rejected: list = []
        cand = parse_items(raw)
        model.log.info("metric_drivers %s %s %s: answer %d chars, %d reasons proposed", t, key, ch["period"], len(raw or ""), len(cand))
        if not cand:
            model.log.info("metric_drivers %s %s %s: nothing parsed; the answer began: %r", t, key, ch["period"], (raw or "")[:300])
        basis = {_norm(str(c.get("explanation") or c.get("statement") or "")): str(c.get("basis", "")).lower() for c in cand}
        for i in verify(cand, allsents, rejected, limit=METRIC_REASONS, judge=False, errors=errs, keep_ids=True):
            b = basis.get(_norm(i["statement"]), "")
            i["basis"] = b if b in ("sequential", "year-over-year", "both") else "year-over-year"
            if _norm(i["statement"]) not in {_norm(c["statement"]) for c in cands}:
                cands.append(i)
        for r in rejected:
            model.log.info("metric_drivers %s %s rejected -> %s", t, key, r)
    rejected = []
    if _judge_on():
        cands = judge_candidates(cands[:METRIC_REASONS * 2], allsents, rejected, errs)
        for r in rejected:
            model.log.info("metric_drivers %s %s rejected -> %s", t, key, r)
    for c in cands:
        c.pop("_ids", None)
    kept = cands[:METRIC_REASONS]
    if errs and not kept:
        return [], errs[0]
    ref = f"{model.company_name(t)} {filing.get('form_type', '10-Q')} for the period ended {filing.get('period_end')}, MD&A"
    items = [{"statement": i["statement"], "quote": i["evidence"][0], "evidence": i["evidence"], "source": ref, "basis": i.get("basis", ""),
              "period": ch["period"]} for i in kept]
    if items:
        _store(acc, key, ch["period"] + _VER, items)
    return items, None


def _mda_text(accession: str) -> str:
    """The MD&A of one stored filing (any section whose name contains MDA / Management)."""
    secs = model.get_sections(accession) or {}
    names = [n for n in secs if "mda" in n.lower() or "management" in n.lower()]
    return "\n\n".join(secs[n] for n in names)


def _chunks(text: str) -> list[str]:
    """The MD&A cut at paragraph breaks into pieces of at most MAX_CHUNK characters (usually one piece)."""
    if len(text) <= MAX_CHUNK:
        return [text]
    out, cur = [], ""
    for p in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(p) > MAX_CHUNK:
            out.append(cur)
            cur = ""
        cur += p + "\n\n"
    return out + ([cur] if cur.strip() else [])


def _cached(acc: str, key: str, cmp: str):
    import json as _j
    try:
        with model.db() as c:
            c.execute(_MCACHE_DDL)
            r = c.execute("SELECT payload FROM metric_drivers WHERE accession=? AND key=? AND cmp=?", (acc, key, cmp)).fetchone()
        return _j.loads(r[0]) if r else None
    except Exception:
        return None


def _store(acc: str, key: str, cmp: str, items: list) -> None:
    import json as _j
    try:
        with model.db() as c:
            c.execute(_MCACHE_DDL)
            c.execute("INSERT OR REPLACE INTO metric_drivers VALUES (?,?,?,?)", (acc, key, cmp, _j.dumps(items)))
    except Exception as e:
        model.log.info("metric_drivers cache not written: %s", e)


_LABELS = re.compile(r"\b(?:Q[1-4]|FY\s?\d{2,4}|fiscal(?:\s+year)?\s+\d{4}|(?:first|second|third|fourth)\s+quarter|\d{4}-\d{2})\b", re.I)


def _claims(text: str) -> str:
    """The sentence without period labels (Q3, fiscal 2027, 2026-10): those name a period, they are not a claim to verify."""
    return _LABELS.sub(" ", text)


def metric_drivers(ticker: str, key: str, basis: str = "10-Q", period: str | None = None) -> dict:
    """Why did metric `key` change? Figures and building blocks from metrics.py (code); reasons from this period's MD&A and the previous
    period's (AI, verified, cached). basis: 10-Q (quarterly) or 10-K (annual).
    -> {"change", "components", "now", "before", "notes", "error"}"""
    import metrics as M
    t = ticker.upper()
    basis = "10-K" if str(basis).lower() in ("10-k", "annual", "fy", "yearly") else "10-Q"
    out = {"ticker": t, "key": key, "change": None, "components": [], "now": [], "before": [], "notes": [], "error": None}
    df = M.table(basis, [t])
    ch = M.metric_change(t, key, basis, period, df=df)
    if "error" in ch:
        out["error"] = ch["error"]
        return out
    expr = next((i.get("expr", "") for i in (M.plan_for([t]) or {}).get("items", []) if i.get("key") == key), "")
    ch["components"] = out["components"] = _components(t, key, basis, ch["period"], df, expr)
    out["change"] = ch
    unit = _unit(ch)
    cur, annual = _find(t, basis, ch["period"])
    if not cur:
        out["notes"].append(f"The {basis} for {ch['period']} is not stored, so no reasons can be given.")
        return out
    extra = (f"This is the annual report; {ch['period']} is its fourth quarter, which the program derived from it. Explain the fourth quarter "
             "or the full year exactly as the text states and say which one it is.") if annual else ""
    if annual:
        out["notes"].append(f"{ch['period']} is a fourth quarter: the explanations come from the annual report, which may describe the full year.")
    out["now"], err = _explain_metric(t, cur, ch, expr, extra)
    out["error"] = err
    if not out["now"] and not err:
        out["notes"].append("The stored MD&A gives no stated reason for this metric.")
    pq = M.prev_quarter(ch["period"]) if basis == "10-Q" else M.prev_year(ch["period"])
    prev, pannual = _find(t, basis, pq)
    pch = M.metric_change(t, key, basis, pq, df=df) if prev else {"error": "not stored"}
    if prev and "error" not in pch:
        pch["components"] = _components(t, key, basis, pq, df, expr)
        pextra = (f"This is the annual report; {pq} is its fourth quarter, derived by the program. Explain the fourth quarter or the full year "
                  "exactly as the text states and say which one it is.") if pannual else ""
        out["before"], err2 = _explain_metric(t, prev, pch, expr, pextra)
        out["error"] = out["error"] or err2
    else:
        out["notes"].append(f"The previous {unit} ({pq}) is not stored, so the reasons cannot be compared with it.")
    return out


# ══ The answer: an in-depth analyst note, every paragraph checked and cited (added) ═══════════════════════════════
_CPROMPT = (
    "You are a senior equity analyst writing a note for an investor who asked about {company}: {question}\n"
    "FIGURES (computed by the program; copy them exactly as written, never recalculate):\n{figs}\n\n"
    "REASONS FOUND IN THE FILINGS (each has an id; the support line is what the filing says):\n{reasons}\n\n"
    "Write an in-depth, well organised analysis from these only. Return ONLY JSON: "
    '{{"headline": "one sentence: what the metric did, using only the FIGURES", '
    '"sections": [{{"title": "short title", "paragraphs": [{{"text": "2 to 4 sentences", "refs": ["R1", "R2"]}}]}}], '
    '"charts": [{{"kind": "...", "metric": "key", "ratio": "key or empty", "why": "a few words"}}]}}.\n'
    "Use ONLY these sections, with exactly these titles, in this order, and cite in each only the reasons listed for it (the program checks this):\n{plan}\n"
    "Give the main causes with the segment, product, price or volume, cost and one-off detail the reasons give. A reason belongs to one section; "
    "do not repeat the same reason or sentence in another section. Skip a section you have nothing to say in. "
    "Rules: every paragraph must cite the ids of the reasons that support it; use only numbers from the FIGURES or from the cited reasons; never add a "
    "cause that no reason states; never calculate; keep every product, segment and company name exactly as in the reasons; say plainly when the "
    "filings give no reason for something. Write like an analyst explaining to a client: specific, connected, no filler.\n"
    "Charts: choose up to 2 that best show the story. kind must be one of: {kinds}. metric must be one of these keys: {metrics}. "
    "For level_and_ratio also give ratio, a margin or ratio key from the same list. You only choose; the program draws them from the filings.\n\nJSON:"
)


def _chart_kinds() -> dict:
    try:
        import metric_charts
        return dict(metric_charts.KINDS)
    except Exception:
        return {"level_bars": "the metric by period", "growth_rates": "growth rates of the metric"}


def _chart_metrics(limit: int = 45) -> dict:
    """Plan metrics the AI may pick for a chart: core lines first. Registries are filled by the earlier M.table() call."""
    import metrics as M
    keys = [k for k in M.LABELS if not k.endswith(("_growth", "_qoq"))]
    keys.sort(key=lambda k: M.TIER.get(k, 2))
    return {k: M.LABELS[k] for k in keys[:limit]}


def _answer_inputs(res: dict) -> tuple[str, str, dict]:
    ch = res["change"]
    figs = [f"{ch['label']} {ch['period']}: {ch['text']}"]
    for c in ch["comparisons"]:
        figs.append(f"versus {c['vs']} ({c['period']}) value {M_fmt(ch, c['value']) if c['value'] is not None else 'n/a'}: change {c['text']}")
    for c in ch.get("context", []):
        figs.append(f"{c['label']} ({c['when']}, {c['period']}): {c['text']}")
    figs += [x.replace("building block", "BUILDING BLOCK", 1) for x in _comp_lines(res.get("components") or [])]
    rid, lines = {}, []
    for tag, items in (("this period", res["now"]), ("previous period", res["before"])):
        for i in items:
            k = f"R{len(rid) + 1}"
            rid[k] = i
            lines.append(f"{k} [{tag}, {i.get('basis', '')}] {i['statement']}\n    support: " + " | ".join(i["evidence"]))
    return "\n".join(figs), "\n".join(lines), rid


def M_fmt(ch: dict, v) -> str:
    import metrics as M
    return M.fmt(v, ch["kind"])


def _fallback_answer(res: dict, rid: dict) -> dict:
    """No AI text: the figures and the verified reasons, laid out plainly."""
    ch = res["change"]
    head = f"{ch['label']} was {ch['text']} in {ch['period']}; " + "; ".join(f"{c['vs']}: {c['text']}" for c in ch["comparisons"]) + "."
    now = [{"text": i["statement"], "refs": [k]} for k, i in rid.items() if i in res["now"]][:6]
    before = [{"text": i["statement"], "refs": [k]} for k, i in rid.items() if i in res["before"]][:4]
    secs = ([{"title": "Why it changed", "paragraphs": now}] if now else []) + ([{"title": "The previous period", "paragraphs": before}] if before else [])
    return {"headline": head, "sections": secs, "ai": False}


def _section_plan(res: dict, rid: dict) -> list[tuple[str, list[str]]]:
    """The sections the note may have and which reasons each may cite, decided by code from what exists: reasons tagged sequential explain the
    move from the previous period, year-over-year ones the move against a year earlier. -> [(title, [reason ids])]."""
    ch = res["change"]
    unit, annual = _unit(ch), ch.get("basis") == "10-K"
    now = [k for k, i in rid.items() if i in res["now"]]
    before = [k for k, i in rid.items() if i in res["before"]]
    tag = lambda k: str(rid[k].get("basis", "")).lower()
    plan: list[tuple[str, list[str]]] = []
    if annual:
        plan.append(("What drove the change this year", now))
    else:
        plan.append((f"What drove the change this {unit}", [k for k in now if tag(k) in ("sequential", "both")]))
        plan.append(("What drove the change versus a year earlier", [k for k in now if tag(k) in ("year-over-year", "both")]))
    if before:
        plan.append((f"How this compares with the previous {unit}", before))
    if res.get("components"):
        plan.append(("Building blocks behind the number", now))
    plan += [("Offsetting factors and risks", now), ("What management expects", now)]
    return [(t, ids) for t, ids in plan if ids]


def _basis_note(res: dict, rid: dict) -> str | None:
    """Code, from the tags alone: say plainly when the filing explains the quarter only against a year earlier (or only sequentially)."""
    ch = res["change"]
    if ch.get("basis") == "10-K" or not res["now"]:
        return None
    tags = {str(i.get("basis", "")).lower() for i in res["now"]}
    unit = _unit(ch)
    seq = bool(tags & {"sequential", "both"}) 
    yoy = bool(tags & {"year-over-year", "both"})
    if yoy and not seq and any("previous" in c.get("vs", "") for c in ch["comparisons"]):
        return (f"The filing explains this {unit}'s {ch['label'].lower()} against a year earlier; it states no reason for the change from the "
                f"previous {unit}, so the explanations in this note are year-over-year.")
    if seq and not yoy:
        return f"The filing explains this {unit}'s {ch['label'].lower()} against the previous {unit}; it states no reason for the change against a year earlier."
    return None


def answer_metric_change(ticker: str, key: str, question: str = "", basis: str = "10-Q", period: str | None = None) -> dict:
    """Full answer to 'why did <metric> change and what changed versus the previous period?'.
    Code: figures and building blocks. AI: reasons from both periods (verified), then the written analysis. Code: checks the analysis'
    numbers, names and citations before it is shown. -> {"headline", "sections", "points", "figures", "components", "charts", ...}"""
    res = metric_drivers(ticker, key, basis, period)
    out = {"ticker": res["ticker"], "key": key, "headline": "", "sections": [], "points": [], "figures": res["change"], "notes": res["notes"],
           "error": res["error"], "ai": False, "charts": [], "components": res.get("components") or []}
    if not res["change"]:
        return out
    figs, reasons, rid = _answer_inputs(res)
    if not rid:
        out["headline"] = _fallback_answer(res, rid)["headline"]
        return out
    ans = None
    try:
        plan = _section_plan(res, rid)
        prompt = _CPROMPT.format(company=model.company_name(res["ticker"]), question=question or f"why did {res['change']['label']} change",
                                 figs=figs, reasons=reasons, unit=_unit(res["change"]),
                                 plan="\n".join(f'- "{t}": cite only {", ".join(ids)}' for t, ids in plan),
                                 kinds=", ".join(f"{k} ({v})" for k, v in _chart_kinds().items()),
                                 metrics=", ".join(f"{k} ({v})" for k, v in _chart_metrics().items()))
        ckey = "ans|" + hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
        hit = _cached("answer:" + res["ticker"], key, ckey)
        if hit:                                                    # the same question over the same evidence is never paid for twice
            ans = hit[0]
        else:
            raw = _ask(prompt)
            known = f"{res['ticker']} {model.company_name(res['ticker'])} {question}"
            errs: list = []
            ans = _check_answer(raw, rid, figs, known, errors=errs, plan=plan)
            if ans:
                ans["charts"] = _check_charts(raw, _chart_kinds(), _chart_metrics())
                _store("answer:" + res["ticker"], key, ckey, [ans])       # only the checked answer is stored
            elif errs:
                out["error"] = out["error"] or errs[0]
    except Exception as e:
        model.log.warning("answer_metric_change (%s %s) skipped: %s", ticker, key, e)
        out["error"] = out["error"] or f"{type(e).__name__}: {str(e)[:160]}"
    if not ans or not ans["sections"]:
        ans = _fallback_answer(res, rid)
    out["charts"] = ans.get("charts", [])
    bn = _basis_note(res, rid)
    if bn and ans.get("ai", True):
        out["basis_note"] = bn
    out["headline"], out["ai"] = ans["headline"] or _fallback_answer(res, rid)["headline"], ans.get("ai", True)

    def srcs(refs):
        return [{"source": rid[r]["source"], "evidence": rid[r]["evidence"], "period": rid[r]["period"], "basis": rid[r].get("basis", ""),
                 "statement": rid[r]["statement"]} for r in refs if r in rid]
    out["sections"] = [{"title": s["title"], "paragraphs": [{"text": p["text"], "sources": srcs(p["refs"])} for p in s["paragraphs"]]}
                       for s in ans["sections"]]
    out["points"] = [p for s in out["sections"] for p in s["paragraphs"]]
    return out


def _check_charts(raw: str, kinds: dict, metrics: dict) -> list[dict]:
    """The AI's chart choices, kept only when the kind and metrics are on the allowed lists. It never supplies data."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        items = (json.loads(m.group(0)) if m else {}).get("charts") or []
    except Exception:
        return []
    out = []
    for c in items:
        k, mt = str((c or {}).get("kind", "")).strip(), str((c or {}).get("metric", "")).strip()
        ratio = str((c or {}).get("ratio", "") or "").strip()
        if k not in kinds or mt not in metrics or any((x["kind"], x["metric"]) == (k, mt) for x in out):
            continue
        if k == "level_and_ratio" and ratio not in metrics:
            continue
        out.append({"kind": k, "metric": mt, "ratio": ratio if k == "level_and_ratio" else "", "why": str((c or {}).get("why", ""))[:80]})
    return out[:2]


def _check_answer(raw: str, rid: dict, figs: str, known: str = "", errors: list | None = None,
                  plan: list[tuple[str, list[str]]] | None = None) -> dict | None:
    """Code: every paragraph must cite real reasons and every number in it must be in the FIGURES or in the reasons THAT PARAGRAPH CITES.
    AI: one request verifies each surviving paragraph and the headline claim by claim - entailed by the figures and the reasons it cites,
    not stated, or contradicted by a figure or another reason. DRIVERS_JUDGE=off skips the AI step."""
    def pool(refs):
        return figs + "\n" + known + "\n" + "\n".join(rid[r]["statement"] + " " + " ".join(rid[r]["evidence"]) for r in refs)
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        model.log.info("answer rejected: no JSON in the model's reply: %r", (raw or "")[:200])
        return None
    try:
        data = json.loads(m.group(0))
    except Exception:
        model.log.info("answer rejected: the JSON did not parse: %r", (raw or "")[:200])
        return None
    secs_in = data.get("sections") or ([{"title": "Key drivers", "paragraphs": data["points"]}] if data.get("points") else [])
    base = figs + "\n" + known
    cand: list[tuple[str, str, list]] = []                          # (title, text, refs)
    for sec in secs_in:
        title = str((sec or {}).get("title", "")).strip()[:80] or "Analysis"
        allowed = None
        if plan is not None:
            hit = next(((t, ids) for t, ids in plan if t.lower() == title.lower()), None)
            if not hit:
                model.log.info("answer section dropped (not one of the allowed sections): %s", title)
                continue
            title, allowed = hit[0], set(hit[1])
        for p in (sec or {}).get("paragraphs") or (sec or {}).get("points") or []:
            text = str((p or {}).get("text", "")).strip()
            given = (p or {}).get("refs") or []
            refs = [r for r in dict.fromkeys(re.findall(r"R\d+", json.dumps(given))) if r in rid]       # ["R1"], "R1, R2" and "[R1]" all count
            if not text or not refs:
                model.log.info("answer paragraph dropped (no valid citation; refs given: %s): %s", json.dumps(given)[:60], text[:90])
                continue
            if allowed is not None and not set(refs) <= allowed:
                model.log.info("answer paragraph dropped (cites a reason that belongs to another section, e.g. a year-over-year reason under the quarter): %s", text[:90])
                continue
            nums = _unsupported_numbers(_claims(text), pool(refs))
            if nums:
                model.log.info("answer paragraph dropped (numbers %s not in its citations): %s", nums, text[:90])
                continue
            cand.append((title, text, refs))
    head = str(data.get("headline", "")).strip()
    if head and _unsupported_numbers(_claims(head), base):
        model.log.info("answer headline dropped (numbers not in the figures): %s", head[:90])
        head = ""
    if _judge_on() and (cand or head):
        source: dict[str, str] = {}                                  # F1.. = the computed figures, E1.. = the filing sentences behind the reasons
        for n, line in enumerate([x for x in figs.splitlines() if x.strip()], 1):
            source[f"F{n}"] = line.strip()
        fids, eid, rids = list(source), {}, {}
        for r, item in rid.items():
            rids[r] = []
            for e in item["evidence"]:
                k = eid.setdefault(e, f"E{len(eid) + 1}")
                source[k] = e
                rids[r].append(k)
        pairs = [(f"p{n}", text, fids + [k for r in refs for k in rids[r]]) for n, (_, text, refs) in enumerate(cand)]
        pairs += [("h", head, fids)] if head else []
        verdict = _judge(source, pairs, errors)
        for n, (_, text, _) in enumerate(cand):
            if verdict.get(f"p{n}"):
                model.log.info("answer paragraph dropped (fact check, %s): %s", verdict[f"p{n}"], text[:90])
        cand = [c for n, c in enumerate(cand) if not verdict.get(f"p{n}")]
        if head and verdict.get("h"):
            model.log.info("answer headline dropped (fact check, %s): %s", verdict["h"], head[:90])
            head = ""
    sections: list[dict] = []
    for title, text, refs in cand:
        if sections and sections[-1]["title"] == title:
            if len(sections[-1]["paragraphs"]) < 5:
                sections[-1]["paragraphs"].append({"text": text, "refs": refs})
        else:
            sections.append({"title": title, "paragraphs": [{"text": text, "refs": refs}]})
    sections = sections[:6]
    if not sections:
        return None
    return {"headline": head, "sections": sections, "ai": True}


# ══ Layout: the checked answer as a structured note (code only, no AI, adds no claims) ══════════════════════════════
def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def answer_markdown(res: dict) -> str:
    """The answer from answer_metric_change() laid out for reading and comparing: figures table, building blocks, the analysis with
    numbered filing references. Quotes stay in the result (they are the proof the checks used) but are not displayed."""
    ch = res.get("figures")
    if not ch:
        return ""
    t = res["ticker"]
    annual = ch.get("basis") == "10-K"
    this = "this fiscal year" if annual else "this quarter"
    L = [f"## {ch['label']} - {model.company_name(t)} ({t}), {'fiscal year' if annual else 'quarter ended'} {ch['period']}"]
    if res.get("headline"):
        L += ["", f"**{res['headline']}**"]
    if res.get("basis_note"):
        L += ["", f"*{res['basis_note']}*"]
    ctx = {c["period"]: c for c in ch.get("context", [])}
    mlabel = next(iter(ctx.values()))["label"] if ctx else ""
    cols = [(c["period"], f"{c['period']} ({c['vs']})", c) for c in reversed(ch["comparisons"])]      # oldest first
    cols.append((ch["period"], f"{ch['period']} ({this})", None))
    rows = [[f"**{ch['label']}**", *[(ch["text"] if c is None else (M_fmt(ch, c["value"]) if c["value"] is not None else "n/a")) for _, _, c in cols]]]
    if mlabel:
        rows.append([mlabel, *[ctx[p]["text"] if p in ctx else "-" for p, _, _ in cols]])
    rows.append([f"{this.capitalize()}'s {ch['label'].lower()} vs that period", *[("-" if c is None else c["text"]) for _, _, c in cols]])
    L += ["", "### Key figures", ""] + _table(["", *[c[1] for c in cols]], rows)
    comps = res.get("components") or []
    if comps:
        prev = {c["vs"]: c for c in comps[0]["comparisons"]}
        heads = ["Building block", ch["period"]] + [f"vs {v}" for v in (x["vs"] for x in comps[0]["comparisons"])]
        crow = [[c["label"], c["text"], *[(next((x["text"] for x in c["comparisons"] if x["vs"] == v), "-")) for v in prev]] for c in comps]
        L += ["", "### Behind the number", ""] + _table(heads, crow)
    order: dict[str, int] = {}
    for sec in res.get("sections") or []:
        L += ["", f"### {sec['title']}"]
        for p in sec["paragraphs"]:
            marks = ""
            for s in p["sources"]:
                n = order.setdefault(s["source"], len(order) + 1)
                if f"[{n}]" not in marks:
                    marks += f"[{n}]"
            L += ["", f"{p['text']} {marks}".rstrip()]
    if not (res.get("sections") or []):
        L += ["", "The stored MD&A gives no stated reason for this period."]
    if order:
        L += ["", "### Sources", ""] + [f"{n}. {s}" for s, n in order.items()]
    if not res.get("ai", True):
        L += ["", "*The written analysis could not be produced; the verified reasons are listed as they are.*"]
    L += [f"*Note: {n}*" for n in res.get("notes") or []]
    if res.get("error"):
        L += [f"*Note: part of the explanation step failed ({res['error']}).*"]
    L += ["", "*Figures are computed from the filings' XBRL data. Every explanation was checked against the filing text before it was shown.*"]
    return "\n".join(L)

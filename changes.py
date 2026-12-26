"""
changes.py - "what changed since the previous filing?"  (new / removed / reworded risk factors and business language)

The AI does all of the reading and judging; code only does structure and checking.
  1. READ. The same section of the latest and of the previous filing is cut into numbered sentences (by sentence ends and line breaks,
     nothing is compared) and the AI reads ALL of it, piece by piece if it is long, listing every distinct topic the section
     discusses with what it says and the sentence numbers that show it. Code resolves the numbers to the filing's own sentences,
     checks every number exactly, and one AI fact check confirms each topic against its sentences. A filing's topic list is stored,
     so next year's comparison reads only the new filing.
  2. COMPARE. The AI is given the two topic lists and decides what is new, no longer there, or reworded, and writes one or two
     sentences on each, citing the topics. Nothing is pre-selected by code.
  3. CHECK. Code checks that the cited topics exist and fit the kind, and that every number comes from them; an AI fact check then
     confirms each sentence claim by claim against the cited filing sentences. Anything not confirmed is dropped.
There is no paragraph matching, word overlap or any other similarity measure.
AI requests, first time for one section pair: one per ~100,000 characters of each filing, plus one fact check each, plus the comparison
and its fact check. A repeat costs nothing (everything is stored).
Only stored filings are used. If the previous filing is not stored, it is fetched from SEC EDGAR once.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import drivers as D
import model

SECTIONS = {"10-K": [("Item_1A_Risk_Factors", "risk factors"), ("Item_1_Business", "business description")],
            "10-Q": [("PartII_Item_1A_Risk_Factors", "risk factors")]}
MIN_SECTION = 1500                    # a section shorter than this is treated as missing
CHUNK = int(os.getenv("CHANGES_CHUNK_CHARS") or 60000)      # characters per reading request
MAX_TOPICS = 150                      # topics kept per filing section
MAX_CHANGES = int(os.getenv("CHANGES_MAX") or 25)
_VER = "|c1"


def _ask(prompt: str) -> str:
    """CHANGES_MODEL (optional, any OpenRouter model id), else DRIVERS_MODEL, else the main model. Topic lists are long, so the output limit is
    raised (CHANGES_MAX_TOKENS, default 8000); a list cut off by a limit is still read up to its last complete entry. The fact checks use
    the drivers model."""
    limit = int(os.getenv("CHANGES_MAX_TOKENS") or 8000)
    name = (os.getenv("CHANGES_MODEL") or os.getenv("DRIVERS_MODEL") or "").strip()
    try:
        if name:
            import llm_provider
            cfg = llm_provider.resolve(name)
            if cfg:
                return model.LLMClient(max_tokens=limit, **cfg).chat(prompt, use_calculator=False)
        key = model._env("OPENROUTER_API_KEY")
        if key:
            return model.LLMClient(api_key=key, max_tokens=limit).chat(prompt, use_calculator=False)
    except Exception as e:
        model.log.warning("changes model call failed (%s) - trying the drivers model", e)
    return D._ask(prompt)


def _items(raw: str) -> list[dict]:
    """The JSON list in the AI's reply. If the reply was cut off before the list closed, every complete entry before the cut is kept."""
    out = D.parse_items(raw)
    if out or not raw:
        return out
    for m in re.finditer(r"\{[^{}]*\}", raw):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _pieces(text: str) -> list[str]:
    """The section cut at paragraph breaks into pieces of at most CHUNK characters (usually one or two)."""
    if len(text) <= CHUNK:
        return [text]
    out, cur = [], ""
    for p in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(p) > CHUNK:
            out.append(cur)
            cur = ""
        cur += p + "\n\n"
    return out + ([cur] if cur.strip() else [])


# ── 1. the AI reads a whole section and lists its topics ─────────────────────────────────────────────────────────
_TPROMPT = """You are reading the {label} section of {company}'s {form} for the period ended {period}. The text is numbered by sentence.
List EVERY distinct topic this part of the section discusses (each separate risk, business matter, policy or exposure), not only the important ones.
For each topic give: "topic" (a name of at most 8 words), "statement" (what the filing says about it, in at most 30 words, faithful to the text, no opinions
and no numbers that are not in the cited sentences), "evidence" (the numbers of the sentences that state it, like ["S4", "S5"]). At most 40 topics.
Return ONLY a JSON list: [{{"topic": "...", "statement": "...", "evidence": ["S12"]}}]

TEXT:
{context}

JSON:"""


def topics(f: dict, name: str, label: str, form: str, text: str, errors: list | None = None) -> list[dict]:
    """The verified topics of one filing section: [{"topic", "statement", "evidence": [filing sentences]}]. Stored per filing."""
    acc = f["accession_no"]
    hit = D._cached(acc, "topics:" + name, _VER)
    if hit:
        return hit
    allsents: list[str] = []
    raw_items: list[dict] = []
    for part in _pieces(text):
        sents = D.sentences(part)
        start = len(allsents) + 1
        allsents += sents
        raw = _ask(_TPROMPT.format(label=label, company=model.company_name(f.get("ticker") or ""), form=form, period=f.get("period_end"),
                                   context=D.numbered(sents, start)))
        got = _items(raw)
        model.log.info("changes topics %s %s: %d topics proposed from %d characters", acc, name, len(got), len(part))
        if not got:
            model.log.info("changes topics %s %s: nothing could be read from the reply, which began: %r", acc, name, (raw or "")[:300])
            if errors is not None:
                errors.append("the AI's reply could not be read")
        for it in got:
            raw_items.append({"metric": str(it.get("topic") or "").strip(), "explanation": it.get("statement"), "evidence": it.get("evidence")})
    rejected: list = []
    kept = D.verify(raw_items, allsents, rejected, limit=MAX_TOPICS, errors=errors, compact=True)
    for r in rejected:
        model.log.info("changes topics %s %s rejected -> %s", acc, name, r)
    out = [{"topic": i["metric"] or "topic", "statement": i["statement"], "evidence": i["evidence"]} for i in kept]
    if out:                                           # an empty result may be a failed call: never stored
        D._store(acc, "topics:" + name, _VER, out)
    return out


# ── 2. the AI compares the two lists ─────────────────────────────────────────────────────────────────────────────
_CHECK_NOTE = (
    "Each ITEM is a summary of a difference between two filings of one company. Source ids that start with N come from the LATEST filing, "
    "those that start with O from the PREVIOUS one. Judge only the facts the summary asserts about what each filing says (for example 'the "
    "latest filing now says X' needs an N sentence saying X; 'the previous filing said Y' needs an O sentence saying Y; a number that "
    "changed needs both). Ignore words such as topic, reworded, added, omitted or now: they describe the comparison, not the filings. "
    "A statement that something is absent from a filing cannot be checked and is ok when the other filing's sentence does state it.\n"
)

_CPROMPT = """You compare two filings of the same company: the PREVIOUS {form} ({prev}) and the LATEST {form} ({cur}), section: {label}.
Below are the topics each filing's section discusses: an id, a topic name and what the filing says. Decide what changed and
report it for an investor. Return ONLY a JSON list:
[{{"kind": "new" or "removed" or "reworded", "summary": "one or two sentences", "new": ["N3"], "old": ["O5"]}}]
- new: a topic only the LATEST filing has. Cite its N ids only.
- removed: a topic only the PREVIOUS filing had. Cite its O ids only.
- reworded: the same topic in both, but meaningfully different (scope, severity, conditions, numbers, emphasis). Cite N and O ids.
- summary: state what the filing(s) say: for new or removed, what the one filing says; for reworded, what the previous filing said and what
  the latest says now. Write facts, not talk about topics (not "the topic was reworded"). Do not write the words new or removed in it (kind says that). Use only the
  statements below: no consequences, opinions or numbers that they do not contain.
- Go through BOTH lists completely before answering. Look specifically for (1) topics that exist in both filings but whose figures, scope,
  conditions or emphasis differ (a changed number is always worth a "reworded" entry that gives both values), (2) topics only the latest
  filing has, (3) topics only the previous filing had.
- Group topics that belong to one story into ONE entry (cite all their ids) instead of several entries about the same subject.
- Skip boilerplate, trivial rewording and topics that are the same on both sides. Most important first, at most {n}.

PREVIOUS:
{old}

LATEST:
{new}

JSON:"""


def _list(prefix: str, ts: list[dict]) -> str:
    return "\n".join(f"{prefix}{n}: {t['topic']} - {t['statement']}" for n, t in enumerate(ts, 1))


def _check_changes(raw: str, old: list[dict], new: list[dict], errors: list | None = None, rejected: list | None = None) -> list[dict]:
    """Code: the cited ids exist and fit the kind, the numbers come from them. AI: each summary is confirmed against the cited sentences."""
    def no(why: str, text: str) -> None:
        if rejected is not None:
            rejected.append(f"{why}: {text[:70]}")

    cand, seen = [], set()
    for it in _items(raw):
        kind, summ = str(it.get("kind", "")).strip().lower(), str(it.get("summary") or "").strip()
        nids = [str(x).strip().upper() for x in (it.get("new") or [])] if isinstance(it.get("new"), list) else re.findall(r"N\d+", str(it.get("new") or ""), re.I)
        oids = [str(x).strip().upper() for x in (it.get("old") or [])] if isinstance(it.get("old"), list) else re.findall(r"O\d+", str(it.get("old") or ""), re.I)
        nids = [x for x in dict.fromkeys(nids) if re.fullmatch(r"N\d+", x) and 1 <= int(x[1:]) <= len(new)]
        oids = [x for x in dict.fromkeys(oids) if re.fullmatch(r"O\d+", x) and 1 <= int(x[1:]) <= len(old)]
        ok = {"new": bool(nids) and not oids, "removed": bool(oids) and not nids, "reworded": bool(nids) and bool(oids)}.get(kind, False)
        if not summ or not ok:
            no("empty, unknown kind or citations that do not fit the kind", summ or kind)
            continue
        key = (kind, tuple(nids), tuple(oids))
        if key in seen:
            continue
        topics_ = [new[int(x[1:]) - 1] for x in nids] + [old[int(x[1:]) - 1] for x in oids]
        known = " ".join(t["statement"] + " " + " ".join(t["evidence"]) for t in topics_)
        bad = D._unsupported_numbers(D._claims(summ), known)
        if bad:
            no(f"numbers {bad} not in the cited topics", summ)
            continue
        seen.add(key)                                 # only a change that passed the checks can make a later one a repeat
        cand.append({"kind": kind, "summary": summ, "nids": nids, "oids": oids})
    if D._judge_on() and cand:
        source: dict[str, str] = {}
        items = []
        for n, c in enumerate(cand):
            cites = []
            for pid, ts in (("N", new), ("O", old)):
                for x in (c["nids"] if pid == "N" else c["oids"]):
                    for k, sent in enumerate(ts[int(x[1:]) - 1]["evidence"], 1):
                        source[f"{x}.{k}"] = sent
                        cites.append(f"{x}.{k}")
            items.append((str(n), c["summary"], cites))
        verdict = D._judge_compact(source, items, errors, context=_CHECK_NOTE)
        for n, c in enumerate(cand):
            if verdict.get(str(n)):
                no(f"fact check, {verdict[str(n)]}", c["summary"])
        cand = [c for n, c in enumerate(cand) if not verdict.get(str(n))]
    out = []
    for n, c in enumerate(cand[:MAX_CHANGES], 1):
        first = (new[int(c["nids"][0][1:]) - 1] if c["nids"] else old[int(c["oids"][0][1:]) - 1])["evidence"][0]
        old_ev = old[int(c["oids"][0][1:]) - 1]["evidence"][0] if c["oids"] and c["nids"] else ""
        out.append({"id": f"C{n}", "kind": c["kind"], "summary": c["summary"], "evidence": first, "old_evidence": old_ev,
                    "refs": c["nids"] + c["oids"]})
    return out


def compare(old: list[dict], new: list[dict], form: str, prev: str, cur: str, label: str, acc: str, name: str,
            errors: list | None = None) -> list[dict]:
    prompt = _CPROMPT.format(form=form, prev=prev, cur=cur, label=label, n=MAX_CHANGES, old=_list("O", old), new=_list("N", new))
    ckey = "cmp|" + hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
    hit = D._cached(acc, "changes:" + name, ckey)
    if hit is not None:
        return hit
    raw = _ask(prompt)
    rejected: list = []
    out = _check_changes(raw, old, new, errors, rejected)
    for r in rejected:
        model.log.info("changes %s rejected -> %s", name, r)
    m = re.search(r"\[.*\]", raw or "", re.S)
    try:
        readable = bool(m) and isinstance(json.loads(m.group(0)), list)
    except Exception:
        readable = False
    if readable and not (errors and not out):         # an unreadable reply or a failed fact check is never stored as "no changes"
        D._store(acc, "changes:" + name, ckey, out)
    return out


# ── the public function ────────────────────────────────────────────────────────────────────────────────────────
def _period(f: dict) -> str:
    return str(f.get("period_end") or f.get("filing_date") or "")


def _label(f: dict, form: str) -> str:
    return f"{form}, period ended {f.get('period_end')}"


def _pair(t: str, form: str):
    def stored():
        return sorted(model.list_filings(t, form), key=_period, reverse=True)
    fl = stored()
    if len(fl) < 2:                       # the previous filing is not stored yet: fetch it once
        try:
            model.ensure_filings(t, [form], limit=2, force_check=True)
        except Exception as e:
            model.log.warning("changes: could not fetch the previous %s for %s: %s", form, t, e)
        fl = stored()
    return (fl[0], fl[1]) if len(fl) >= 2 else None


def what_changed(t: str, form: str = "10-K") -> dict:
    t, form = t.upper(), form if form in SECTIONS else "10-K"
    res: dict = {"ticker": t, "form": form, "sections": [], "error": None, "sources": []}
    pair = _pair(t, form)
    if not pair:
        res["error"] = f"Only one stored {form} for {t}, so there is nothing to compare with."
        return res
    cur, prev = pair
    res["current"], res["previous"] = _label(cur, form), _label(prev, form)
    res["sources"] = [f"{model.company_name(t)} {res['current']}", f"{model.company_name(t)} {res['previous']}"]
    cs, ps = model.get_sections(cur["accession_no"]), model.get_sections(prev["accession_no"])
    for name, label in SECTIONS[form]:
        a, b = ps.get(name, ""), cs.get(name, "")
        sec = {"label": label, "stats": None, "items": [], "note": None}
        res["sections"].append(sec)
        if len(a) < MIN_SECTION or len(b) < MIN_SECTION:
            sec["note"] = f"The {label} section is missing or too short in one of the two stored filings."
            continue
        errs: list = []
        try:
            cur_f, prev_f = dict(cur, ticker=t), dict(prev, ticker=t)
            old_t = topics(prev_f, name, label, form, a, errs)
            new_t = topics(cur_f, name, label, form, b, errs)
            if not old_t or not new_t:
                sec["note"] = (f"The {label} could not be read reliably in one of the two filings" + (f" ({errs[0]})." if errs else "."))
                continue
            items = compare(old_t, new_t, form, res["previous"], res["current"], label, cur["accession_no"], name, errs)
        except Exception as e:
            model.log.warning("changes (%s %s %s) skipped: %s", t, form, label, e)
            sec["note"] = f"The explanation step failed ({type(e).__name__})."
            continue
        sec["items"] = items
        n = {k: sum(1 for i in items if i["kind"] == k) for k in ("new", "removed", "reworded")}
        sec["stats"] = {"old_topics": len(old_t), "new_topics": len(new_t), **n}
        model.log.info("changes %s %s %s: %d topics before, %d now, %d changes passed the checks", t, form, label, len(old_t), len(new_t), len(items))
    return res


# ── presentation ───────────────────────────────────────────────────────────────────────────────────────────────
_KIND = {"new": "New", "removed": "No longer in the filing", "reworded": "Reworded", "modified": "Reworded"}


def _bullet(i: dict) -> str:
    return f"**{_KIND[i['kind']]}:** {i['summary']}"


def _stats_line(label: str, s: dict) -> str:
    return (f"{label.capitalize()}: the AI read {s['new_topics']} topics in the latest filing and {s['old_topics']} in the previous one; "
            f"{s['new']} new, {s['removed']} no longer there and {s['reworded']} reworded.")


def to_markdown(res: dict) -> str:
    if res.get("error"):
        return res["error"]
    out = [f"Comparison of {res['ticker']}: latest {res['current']} vs previous {res['previous']}."]
    for sec in res["sections"]:
        out.append(f"\n{sec['label'].capitalize()}")
        if sec["note"]:
            out.append(sec["note"])
        if sec["stats"]:
            out.append(_stats_line(sec["label"], sec["stats"]))
        out += ["- " + _bullet(i) for i in sec["items"]]
        if sec["stats"] and not sec["items"] and not sec["note"]:
            out.append("No change substantial enough to describe was found.")
    return "\n".join(out)


def change_blocks(t: str, form: str = "10-K") -> list:
    """Report blocks (same block types as drivers.driver_blocks). Empty when nothing can be compared."""
    try:
        res = what_changed(t, form)
    except Exception as e:
        model.log.warning("changes section skipped for %s: %s", t, e)
        return []
    if res.get("error"):
        return [("note", res["error"])]
    blocks: list = [("h3", f"What changed since the previous {form}")]
    shown = False
    for sec in res["sections"]:
        if sec["stats"]:
            blocks.append(("p", f"**{sec['label'].capitalize()}.** " + _stats_line(sec["label"], sec["stats"])))
        if sec["items"]:
            blocks.append(("bullets", [_bullet(i) for i in sec["items"]]))
            shown = True
    blocks.append(("note", f"Latest {res['current']} compared with {res['previous']}. The AI read both sections in full and described the "
                           "changes; each description was checked against the filing text."
                           + ("" if shown else " No change substantial enough to describe was found.")))
    return blocks

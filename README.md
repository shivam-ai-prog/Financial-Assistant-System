# Financial Assistant

A multi-agent assistant that answers questions about public companies from their SEC filings (10-K, 10-Q, 8-K) and writes financial reports. It runs as a Gradio app (`python app.py`) on LangGraph. Filings, sections, text chunks and vectors are stored in SQLite; a vector index (`vectorstore.py`, SQLite or Qdrant) sits on top of the chunks. Language models come from OpenRouter.

Product goal: an AI financial-research platform for analysts and small funds, where every figure and every claim can be traced to a filing.

---

## How the whole system works, end to end

**1. Filings come in (once per company).** When a company is asked about for the first time, `model.py` downloads its recent 10-K, 10-Q and 8-K filings from SEC EDGAR, cuts each into Items (Business, Risk Factors, MD&A, financial statements), splits the text into chunks, embeds them and stores everything in SQLite plus a vector index. `facts.py` also downloads the company's XBRL data from the SEC and stores every standard monetary fact per filing, checked against the filing text. After that, questions are answered from the stored data and work offline.

**2. A question arrives.** `app.py` sends it to `agents/graph.py`. The planner model decides, with no keyword rules, which route to take and which companies are meant.

**3. Specialists gather evidence with tools** (`agents/tools.py`, each with an allow-list, call limits and a result cap):
- *Numbers* come from `metrics.py`. The AI plans the metric formulas for the company (for example `NetIncomeLoss / StockholdersEquity`), code validates and computes them from the XBRL facts. The AI never produces a figure. The calculator (`model.py`) does any extra arithmetic.
- *Text* comes from retrieval: a hybrid dense plus keyword search, reranked, returning passages from the right filing and section.
- *"Why did it change?"* goes to `drivers.py`: code computes the figures and the building blocks, the AI reads the MD&A of this period and the previous one and extracts the reasons, code and a second AI pass verify each reason, and the AI then writes an analyst note in which every paragraph cites those reasons.
- *"What changed between two filings?"* goes to `changes.py`, which reads both sections completely and compares them.
- *Charts* are chosen by the AI and drawn by code from the stored figures. *Reports* are built by `report.py`.

**4. The writer composes the answer.** The main model writes the final answer from the evidence. Checked answers (metric explanations) are shown exactly as verified, so the writer cannot change them.

**5. The reviewer checks it.** `reviewer.py` audits every figure in AI-written text against the tables and asks one AI request to find contradictions. Anything that fails is rewritten once, then removed. Nothing is replaced by a guess.

**6. The user sees** the answer with numbered citations, charts, and a downloadable `.docx` for full reports.

The thread through all of it: code finds and calculates, the AI reads, explains and verifies, and anything that cannot be confirmed is left out and said so.

---

## The rules the whole system follows

1. **The AI reads, explains, chooses and verifies. Code finds, calculates, draws and checks exact arithmetic or structure.**
2. **No number reaches the user unless it comes from the stored filings, the XBRL facts, the metrics engine or the calculator.** The AI never produces or changes a figure.
3. **No hardcoded sector rules.** Banks, retailers and chip makers go through the same code. The AI decides which metrics matter for each company.
4. **No similarity heuristics** (no trigram or word-overlap matching). Claims are checked by the AI, claim by claim, against the cited sentences.
5. **No quotes are displayed.** Answers carry numbered citations, and the references list points to the filing section.
6. **Fail closed.** If something cannot be confirmed (an unreadable reply, a failed request), it is not shown. The answer says what could not be verified and never reports "no changes" when the check simply failed.

---

## How a question flows

```
question -> planner -> (qa | analyst | chart | report | clarify) -> writer -> reviewer -> answer
```

| Stage | What it does |
|---|---|
| planner | The planner model alone decides the route and the companies (no keyword rules). |
| qa | Answers filing questions: searches the stored filings, uses the calculator. |
| analyst | Performance, benchmarking, "why did it change", filing comparison. Uses the metrics engine, drivers and changes tools. |
| chart | Draws charts. The AI chooses what to draw; the numbers come from the metrics engine. |
| report | Builds the full financial report (Markdown and `.docx`). |
| writer | The main model writes the final answer from the evidence the agents gathered. Checked answers (metric explanations) are shown as they are. |
| reviewer | Checks AI-written text against the tables, then fixes or removes what does not hold up. |

---

## Where the filings come from and how they are stored (`model.py`)

1. **Download.** Filings are fetched from SEC EDGAR with `edgartools` (10-K, 10-Q, 8-K; amendments such as 10-K/A are skipped, by form name and by the cover page). `EDGAR_IDENTITY` ("Your Name your@email.com") is required by the SEC. A company seen for the first time is downloaded automatically. SEC checks are throttled per company and form (`CHECK_INTERVAL_HOURS`, default 12), and the system works offline from stored data. A filing under 30,000 characters is not saved and is retried next time. PDF 10-Ks can also be ingested.
2. **Cut into sections.** The text is split into Items (Item 1 Business, 1A Risk Factors, 7 MD&A, 8 Financial Statements and so on). For companies without "Item N." headings there is a fallback on plain section titles. For 10-Qs there is a third fallback that keeps all text when only some headings exist (JPMorgan).
3. **Chunk and embed.** Each section is cut into chunks of about 1,500 characters with 200 overlap, and each chunk is embedded (`BAAI/bge-base-en-v1.5`).
4. **Store.** The filing, its sections, its chunks and the vectors are written in one SQLite transaction, then the vector index is updated. A failure in the index never loses data.

---

## Retrieval (RAG)

Used by chat questions, the written parts of reports and the metric explanations. `model.retrieve_ex()` is a hybrid search:

1. **Which filing and sections.** A question profile (`intents.py`) says whether the question is numbers or qualitative (risks, business, strategy) and which sections matter. Qualitative questions search only the newest filing and the relevant sections.
2. **Two searches, fused.** A dense vector search (cosine similarity over the stored embeddings, with filters for company, form, year and section) and a keyword search (BM25). The two ranked lists are merged with reciprocal rank fusion.
3. **Rerank.** A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) rescores the best candidates against the question as asked. If it cannot load, the system continues without it.
4. **Adjust.** For number questions, tables and statement keywords get a boost. For qualitative questions, boilerplate and number-heavy tables are penalised. Passages from the newest filing get a small boost.
5. **Choose.** For broad qualitative questions the pick covers the whole section: the best passage from each zone of the section, so no risk category is crowded out. Results are returned in filing order.

Two parts of the system deliberately do not use retrieval: the metric figures (XBRL facts and code) and filing comparison, which reads the whole section so that nothing is missed.

---

## What the system can do

- **Answer questions about filings**, with numbered citations.
- **Compute metrics** for any company on SEC EDGAR from XBRL facts. The AI plans the metric list per company as formulas, and code validates and computes them. A value that cannot be computed is shown as n/a.
- **Explain why a metric moved** ("why did operating income change?"). Figures come from code. Reasons come from this period's MD&A and the previous period's MD&A. Every reason and every paragraph of the written note is checked against the filing. The note is shown in sections:
  - what drove the change this quarter (sequential)
  - what drove it versus a year earlier
  - building blocks (only if the metric has components)
  - a code-written note when the filing explains only one of the two comparisons
- **Charts with metric explanations**: the AI chooses up to 2 charts (a metric by period, its growth rates, or the metric against a margin) and `metric_charts.py` draws them from the stored figures. The AI never supplies a data point.
- **Compare two filings** (latest vs previous 10-K or 10-Q) for risk factors and the business description, fully AI-driven. See below.
- **Score and compare companies**: scorecard, year-over-year and quarterly KPIs, peer table.
- **Analytical frameworks** from verified XBRL facts: DuPont, ROIC vs cost of capital, Altman Z, Beneish M, cash-flow quality (annual data; Altman and Beneish are not computed for banks and insurers).
- **Full financial report**: business overview, key risks, drivers, commentary and investment considerations, reviewed against the tables.
- **Charts**: interactive in the chat, static in the Word report.

---

## Filing comparison (`changes.py`)

Entirely AI-driven. No Python heuristics select which passages are compared.

1. **Read.** The AI reads the whole section in pieces (default 60,000 characters). Sentences are numbered across all pieces. It lists every topic the section discusses: a topic name, a statement of at most 30 words, and the sentence numbers it came from.
2. **Verify topics.** Code resolves the sentence numbers and checks every number exactly. The AI fact-checks each statement against its cited sentences, in batches of 25 per request, one short verdict per item. Topics are cached per filing.
3. **Compare.** The AI receives the old and new topic lists and returns what is new, removed or reworded. For reworded items it states what each filing says, with both values for a changed number. Related topics are grouped into one entry.
4. **Verify changes.** Code checks that the cited ids fit the kind of change and that every number appears in the cited topics. The AI fact-checks each summary against the cited sentences of the latest (N) and previous (O) filing.

Only changes that pass every check are shown. If the fact check cannot confirm or reject items, the result says so.

Cost: reading and fact-checking a section is about 4 to 6 requests per filing, cached. The comparison itself is 1 request plus fact-check batches, cached by prompt.

---

## Setup

Requirements: Python 3.11+, an OpenRouter API key, and an SEC identity string. The first run downloads the embedding model (and the reranker) from Hugging Face; a GPU is used if available, else the CPU.

```
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Create a `.env` file next to `app.py` with your keys and model names. Never commit this file, and rotate any key that has been shared.

```
OPENROUTER_API_KEY=...
EDGAR_IDENTITY=Your Name your@email.com
LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
```

Run the app (opens at http://127.0.0.1:7860):

```
python app.py
```

Run the tests (they use stand-ins for the AI and make no real requests):

```
python -m pytest tests_v2 -q
```

---

## Configuration (environment variables)

Set these in `.env`. Everything has a default.

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | required | OpenRouter key |
| `EDGAR_IDENTITY` | required | Identity string sent to the SEC |
| `LLM_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | The main model (writer, metric planner and others) |
| `LLM_BASE_URL`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE` | OpenRouter, 4000, 0.3 | Main model settings |
| `LLM_DISABLE_REASONING` | true | Turns off hidden reasoning on OpenRouter models |
| `EMBED_MODEL`, `RERANK_MODEL`, `USE_RERANKER` | bge-base-en-v1.5, ms-marco MiniLM, true | Retrieval models. After changing `EMBED_MODEL`, vectors are rebuilt by `reembed_stale()` |
| `RERANK_POOL`, `RERANK_POOL_QUAL`, `RERANK_MAX_LEN` | 24, 60, 320 | How many passages the reranker rescores, and their length |
| `MAX_CONTEXT_CHARS` | 28000 | Evidence passed to the model per question |
| `CHECK_INTERVAL_HOURS` | 12 | How often SEC is asked for new filings per company and form |
| `MIN_FILING_CHARS` | 30000 | Smaller filings are not saved |
| `DATA_DIR`, `PDF_DIR`, `DEVICE` | `./data`, `./data/pdfs`, auto | Storage locations and compute device |
| `APP_HOST`, `APP_PORT` | 127.0.0.1, 7860 | Where the app listens |
| `WRITER` | on | `off` skips the writer model |
| `WRITER_MAX_TOKENS`, `REVIEWER_MAX_TOKENS`, `PLANNER_MAX_TOKENS`, `PLANNER_MAX_TOKENS_RETRY` | per module | Reply limits of those models |
| `REVIEWER_MODEL` | main model | Model used by the reviewer |
| `DRIVERS_MODEL` | main model | Model used for metric explanations and fact checks |
| `DRIVERS_MAX_TOKENS` | 3000 | Reply limit of the drivers requests |
| `DRIVERS_CHUNK_CHARS` | 100000 | MD&A piece size when explaining a metric |
| `DRIVERS_JUDGE` | on | `off` disables the AI fact check of metric explanations |
| `DRIVERS_JUDGE_BATCH` | 25 | Items per fact-check request in compact mode |
| `CHANGES_MODEL` | drivers model, else main | Model used for filing comparison |
| `CHANGES_CHUNK_CHARS` | 60000 | Piece size when reading a section |
| `CHANGES_MAX_TOKENS` | 8000 | Reply limit of the comparison requests |
| `CHANGES_MAX` | 25 | Maximum changes shown per section |
| `PLAN_MAX_TOKENS` | 7000 | Reply limit when the AI plans a company's metrics |
| `AGENT_MAX_STEPS`, `AGENT_CONTEXT_CHARS` | per module | Limits for the ReAct agents |
| `COVERAGE` | all | `list` restricts companies to a chosen list |
| `FRAMEWORKS`, `FRAMEWORKS_AI`, `WACC_PERCENT` | per module | Analytical frameworks switches and the cost-of-capital assumption |
| `REPORT_CHANGES`, `CHART_NOTES`, `CASES_AI`, `EVIDENCE_CHARS` | per module | Report and chart options |

Models on the free OpenRouter tier are sometimes under maintenance (a 404 "provider returned error"). If the metric planner fails, the system falls back to a basic plan (revenue, net income, assets, equity, net margin) and the evaluation runner refuses to run on it. Switch the main model in `.env` and retry.

---

## Files

| File | Role |
|---|---|
| `app.py` | Gradio chat app: company box, chat, charts, report download |
| `model.py` | Configuration, SQLite store, SEC download and ingestion, section splitting, chunking, embeddings, hybrid retrieval, LLM client, safe calculator |
| `vectorstore.py` | Vector index over the stored chunks (SQLite or Qdrant) |
| `intents.py` | Question profile: numbers or qualitative, which sections to search |
| `companies.py` | Company directory and name resolution for every SEC-listed company |
| `facts.py` | XBRL facts stored per filing and verified against the filing text |
| `metrics.py` | AI-planned metrics, scorecard, peer comparison, metric changes |
| `frameworks.py` | DuPont, ROIC, Altman Z, Beneish M, cash-flow quality |
| `drivers.py` | Reasons behind metric moves, from the MD&A; the checked analyst note; the shared fact-check code |
| `changes.py` | Filing comparison |
| `report.py` | Performance review and full report (Markdown and `.docx`) |
| `reviewer.py` | Checks AI-written report text against the tables |
| `charts.py` | Plotly and matplotlib charts for reports and chat |
| `metric_charts.py` | The charts that go with a "why did this metric change" answer |
| `agents/graph.py` | LangGraph multi-agent flow |
| `agents/tools.py` | Tools the agents use, with guardrails (allow-list, call limits, result cap) |
| `eval_set.json`, `eval_checks.py`, `run_eval.py` | Evaluation harness (below) |
| `diag_chunks.py` | Free diagnostic: MD&A size per filing and the AI requests that reading it would cost |
| `tests_v2/` | Test suite |

---

## Evaluation harness

A fixed set of questions with code-only checks (no AI judge), so quality can be tracked as the system changes.

```
python run_eval.py --dry                  show the plan and the request estimate, run nothing
python run_eval.py --only bank-jpm-nii    run one case
python run_eval.py --limit 3              run the next 3 cases not yet stored
python run_eval.py --budget 30            stop before a case that could pass 30 requests
python run_eval.py --prep                 also download missing filings first
python run_eval.py --force                re-run stored cases
python run_eval.py --report               rebuild eval_results/report.md from stored results
```

`eval_set.json` has 14 cases (11 runnable, 3 manual) across tech, banks and retail. Checks: figures computed, headline present, written by the AI, sections present, paragraphs cited, citations resolve, numbers supported, headline numbers come from the figures, both comparisons covered (warning), no forbidden terms. Each case ends as PASS, WARN or FAIL, and the runner counts the AI requests used. It will not run a case when the metric plan is the fallback or when the closest metric does not match the asked one.

Results so far: NVDA, JPM and WMT PASS. BAC needs a re-run (the first attempt ran on a fallback plan after a model error).

---

## Costs and the free tier

The free OpenRouter tier allows about 50 requests per day. Rough costs, all cached after the first run:

| Task | Requests |
|---|---|
| Explain one metric, normal filing (NVDA, WMT) | about 6 |
| Explain one metric, large bank filing (BAC) | about 12 |
| Filing comparison, one company, risk factors + business | about 15 on first run, 0 on repeat |

Run diagnostics that cost nothing (`diag_chunks.py`, `run_eval.py --dry`) before spending requests, and batch changes into one real run.

---

## Known limits and open items

- Citations in metric explanations point to the filing section, not yet to the exact paragraph.
- Filing comparison is one comparison request per section, so results can vary slightly between runs. A theme-by-theme comparison with a final importance ranking is planned.
- The chat writer can still add text that was not verified when answering a `what_changed` question. The plan is to route those answers through the checked-answer path.
- JPM 10-K MD&A extraction returns only about 400 characters. Likely cause (not yet confirmed): `model.py` has a fallback that keeps all text for 10-Qs whose headings are partly missing, but the 10-K path has no such fallback. The fix is to use the same approach for 10-Ks.
- Repeated SEC "submissions" downloads (about 146 calls for JPM) do not come from `model.py`, whose SEC checks are throttled to once per 12 hours; they are made by the XBRL fact loading in `facts.py`.
- The 10-K and 10-Q section splitters use regular expressions on headings. That is structural, not a content rule, but a company with unusual headings may be stored as one large section.
- No transcripts, news, prices or consensus estimates yet, so tone, guidance-vs-actual from calls, valuation and forecast need new data sources.

---

## Roadmap

1. **Trusted research.** Metric explanations and filing comparison (done for the three starting sectors; quarterly and annual).
2. **Filing digest.** Read each filing once into a broader digest: reasons, guidance, risks, segments.
3. **Earnings brief**, then **monitoring and AI-written alerts** with per-user rules.
4. **Accounts, workspace, export.**
5. **Transcripts and tone**, then **portfolio, valuation and forecast** (needs a licensed market-data source).

Starting universe: NVDA, TSLA, META, GOOGL (tech); JPM, GS, BAC (banks); WMT, AMZN (retail).

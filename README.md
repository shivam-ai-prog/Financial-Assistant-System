# Financial Assistant

An AI financial research assistant built on SEC filings. Ask a question about any US-listed company in plain language and get an answer in which every figure comes from the company's own filings, every claim is cited, and anything that cannot be confirmed is left out.

---

## Vision

Financial research today is slow and hard to trust. Analysts read hundreds of pages of 10-Ks and 10-Qs, copy numbers into spreadsheets, and compare filings by eye. General-purpose AI tools are fast, but they invent figures and cannot show where a statement came from.

The vision is a research platform that does the reading for the analyst without asking them to trust the AI blindly. The AI reads, explains and compares. Code calculates. A verification layer checks every claim against the filing before anything is shown. The result is the speed of AI with the traceability of a spreadsheet.

## Goals

- **Trust first.** No number reaches the user unless it comes from stored filings, XBRL facts or the calculation engine. No claim is shown unless the filing supports it.
- **Works for any company and any industry.** Banks, retailers and chip makers go through the same code. The AI decides which metrics matter for each company, so there are no sector-specific rules.
- **Explain, not just report.** Show what changed, why it changed, and what the company said about it, in depth and with numbered citations.
- **Stay current.** Watch for new filings and tell users what changed in them.
- **Look forward, not only back.** Scenario-based forecasts whose assumptions are drawn from, and cited to, what the company has said.
- **Serve professionals.** The first users are analysts and small funds who need research they can verify and reuse.

---

## Design principles

1. **The AI reads, explains, chooses and verifies. Code finds, calculates, draws and checks exact arithmetic and structure.**
2. **Numbers come from data, never from the AI.** XBRL facts, the metrics engine and the calculator are the only sources of figures.
3. **No hardcoded sector rules.** What a metric means for an industry is decided from the data a company reports.
4. **No similarity heuristics.** Claims are verified semantically by the AI, claim by claim, against the cited sentences. No word-overlap or fuzzy matching decides what is true.
5. **Cited, not quoted.** Answers carry numbered citations that point to the filing and section. Long quotations are not displayed.
6. **Fail closed.** An unreadable reply, a failed check or an unconfirmed claim means the text is not shown, and the answer says what could not be verified.

---

## How it works

### 1. Filings are collected and stored

When a company is asked about for the first time, the system downloads its recent 10-K, 10-Q and 8-K filings from SEC EDGAR. Amendments are skipped. Each filing is then processed in four steps:

- **Section split.** The text is divided into Items (Business, Risk Factors, MD&A, financial statements and so on). When a company does not use standard "Item N." headings, fallbacks use plain section titles or keep all text in a covering structure so nothing is lost.
- **Chunking and embedding.** Sections are cut into overlapping chunks of about 1,500 characters and embedded with `BAAI/bge-base-en-v1.5`.
- **Storage.** The filing, sections, chunks and vectors are written to SQLite in one transaction. A vector index (SQLite or Qdrant) sits on top of the chunks.
- **Structured facts.** The company's XBRL data is downloaded from the SEC. Every standard monetary fact is stored per filing and checked against the filing text. Periods are detected by date and length, so 52/53-week years and any fiscal year end work.

After this first load, questions are answered from stored data and work offline. New filings are picked up on a schedule.

### 2. A question is routed

The Gradio app sends the question to a LangGraph multi-agent flow:

```
question -> planner -> (qa | analyst | chart | report | clarify) -> writer -> reviewer -> answer
```

The planner model alone decides the route and the companies. There are no keyword rules.

### 3. Specialists gather evidence with tools

Each agent uses guarded tools (allow-list, call limits per tool, step cap, result size cap, errors returned as text):

- **Numbers** come from the metrics engine and the calculator.
- **Text** comes from hybrid retrieval over the stored filings.
- **"Why did it change?"** goes to metric drivers.
- **"What changed between filings?"** goes to filing comparison.
- **Charts** are chosen by the AI and drawn by code from stored figures.
- **Reports** are built by the report pipeline.

### 4. The answer is written and reviewed

The writer composes the final answer from the gathered evidence. Answers that were already verified sentence by sentence (metric explanations) are shown exactly as verified. The reviewer then audits every figure in AI-written text against the tables, asks the AI to find contradictions, lets the writer fix problems once, and removes anything that still fails. Nothing is replaced by a guess.

### 5. The user sees a cited result

The answer arrives with numbered citations, charts where useful, and a downloadable Word report for full reports.

---

## Architecture

```
                         User
                          |
                    Gradio app
                          |
        +-----------------+------------------+
        |        Agents (LangGraph)          |
        |  planner -> specialists -> writer  |
        |   (qa, analyst, chart, report)     |
        |                -> reviewer         |
        +-----------------+------------------+
                          |
      +---------+---------+---------+-----------+
      | Metrics | Retrieval| Metric  | Filing    |
      | engine  | (hybrid) | drivers | comparison|
      +---------+---------+---------+-----------+
                          |
          Shared verification layer
   (exact number check in code + AI claim-level fact check)
                          |
      +----------------+--+-------------+
      | SQLite store   | Vector index   | SEC EDGAR + XBRL |
      +----------------+----------------+------------------+
```

### Components

**Metrics engine (`metrics.py`, `facts.py`).** The AI plans, per company, which metrics matter and writes each as a formula over XBRL concepts (for example `NetIncomeLoss / StockholdersEquity`). Code validates every formula (known concepts, consistent units) and computes it from the stored, filing-verified facts. A second AI pass reviews coverage. A value that cannot be computed is n/a. The plan is stored so results are reproducible and auditable.

**Retrieval (`model.py`).** A hybrid search chosen by question type:
1. A question profile says whether the question is about numbers or is qualitative (risks, business, strategy) and which sections matter.
2. A dense vector search (cosine similarity with filters for company, form, year and section) and a BM25 keyword search run in parallel and are fused by reciprocal rank fusion.
3. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescores the best candidates.
4. Scores are adjusted: tables and statement keywords are boosted for numbers questions; boilerplate and number-heavy tables are penalised for qualitative ones.
5. For broad qualitative questions, a coverage pick takes the best passage from each zone of the section so no topic is crowded out.

**Metric drivers (`drivers.py`, `metric_charts.py`).** Explains why a metric moved:
1. Code computes the change and its building blocks.
2. The AI reads the MD&A of the current and previous period and extracts the reasons, each tied to numbered sentences.
3. Code resolves every citation and checks that every number appears in the cited evidence.
4. The AI fact-checks each reason claim by claim (entailed, not stated or contradicted).
5. The AI writes an in-depth analyst note whose every paragraph cites the verified reasons. Code decides which sections are allowed, so a reason about a year-over-year move cannot appear under "this quarter". When the filing explains only one of the two comparisons, a code-written note says so.
6. The AI chooses up to two charts and `metric_charts.py` draws them from stored figures.

**Filing comparison (`changes.py`).** Fully AI-driven, with no code that selects passages:
1. The AI reads a whole section (risk factors or business description) of each filing in pieces, with every sentence numbered, and lists every topic with its evidence.
2. Code resolves the evidence and checks numbers; the AI fact-checks each topic. Topics are stored per filing.
3. The AI compares the two topic lists and reports what is new, removed or reworded, stating both values when a number changed and grouping related topics into one entry.
4. Code checks the citations and numbers; the AI fact-checks each summary against the cited sentences of the latest and previous filing.

**Shared verification layer.** The same two-step check protects every feature: exact structural and numeric checks in code, then a claim-level AI fact check. Unconfirmed items are dropped.

**Reports and frameworks (`report.py`, `frameworks.py`, `reviewer.py`).** Full reports combine computed tables, analytical frameworks and AI commentary, then the reviewer audits the commentary against the tables.

**Charts (`charts.py`).** Interactive Plotly charts in the chat and static charts in the Word report. The AI chooses what to draw; the numbers always come from the metrics engine.

---

## Current features

**Ask anything about a filing.** Questions about business, risks, strategy, legal matters or financial results, answered with numbered citations from the stored filings.

**Metrics for any company.** Scorecards, year-over-year and quarterly KPIs and peer tables for any company on SEC EDGAR, with metrics planned by the AI for each company's industry.

**Why did it change?** An in-depth analyst note for any metric (operating income, a margin, net interest income, free cash flow and so on). It covers what drove the move this quarter, what drove it versus a year earlier, and the building blocks behind it, with charts and a comparison table.

**Filing comparison.** Compare the latest filing with the previous one, quarterly or annual, for risk factors and the business description. It finds new topics, removed topics and reworded topics, including changed figures.

**Analytical frameworks.** DuPont, ROIC versus cost of capital, Altman Z-score, Beneish M-score and cash-flow quality, computed from verified XBRL facts. Altman and Beneish are not computed for banks and insurers.

**Full financial reports.** Business overview, key risks, drivers, commentary and investment considerations for one or several companies, delivered as Markdown and a Word document, with commentary audited by the reviewer.

**Charts.** Trends, comparisons, margin panels and revenue bridges for any metric the companies report.

**Multi-company comparison and peers.** Benchmark several companies, or ask for a company's peers.

**Trust and traceability.** Numbered citations, a source list, figures from code only, and an explicit statement when something cannot be compared or verified.

---

## Forecast

Forecasting is a priority feature of the platform and is planned, not yet built. It follows the same rules as everything else: the numbers come from code and data, and the AI reads, explains and verifies.

**What it will do**
- Project the key lines for a company (revenue, operating income, margins, earnings per share, cash flow) for the coming quarters and years, as a range with a base, upside and downside case, not a single number.
- Build each scenario from drivers the filings and management actually discuss: segment growth, pricing and volume, cost trends, capital spending, and guidance.
- Show how the forecast compares with the company's own guidance and, once consensus data is available, with analyst estimates.
- Explain every assumption in plain language with citations to the filing text it came from, and show how the result changes when an assumption changes.

**How it will work**
1. **History.** The metrics engine supplies the verified historical series from XBRL facts.
2. **Drivers.** The filing digest supplies the reasons, guidance and segment information the company has stated. The AI reads these and proposes the assumptions for each scenario, each tied to cited sentences.
3. **Calculation.** Code computes the projections from the historical series and the assumptions with explicit, inspectable formulas. The AI never produces a forecast figure itself.
4. **Verification.** The shared verification layer checks that every assumption is supported by the cited text and that every number in the explanation matches the calculation.
5. **Presentation.** Charts draw the history and the scenario range, and the written note explains the story behind each case.

**What it needs**
- The filing digest (Phase 2), so that guidance and drivers are available in structured form.
- Licensed market data and consensus estimates, for prices, estimate comparison and valuation (Phase 5).
- Backtesting against past filings, so the forecasting method is measured against what actually happened before it is shown to users.

---

## Future features

The roadmap moves from trusted research toward an always-on research platform.

**Phase 1: Trusted research (current focus).**
- Filing comparison deepened: risk-factor comparison theme by theme with an importance ranking, plus guidance versus actual, segment changes and a unified "Filing comparison" experience for quarterly and annual filings.
- Answers to filing-comparison questions routed through the checked-answer path so every sentence shown is verified.
- More reliable section extraction for unusual filing layouts, so large banks' MD&A is always read in full.

**Phase 2: Earnings brief and filing digest.**
- A filing digest: each filing read once into a structured summary of reasons, guidance, risks and segments, reused by every other feature.
- An earnings brief: a short, cited summary of a new filing for each covered company.

**Phase 3: Monitoring and alerts.**
- A monitor that detects new filings automatically.
- AI-written alerts that say what changed and why it matters, delivered by email, with per-user rules (companies, topics, thresholds).

**Phase 4: Platform.**
- User accounts and a saved workspace.
- Watchlists, saved questions and a history of comparisons.
- Export to Word, PDF and spreadsheet, and upload of the user's own documents.

**Phase 5: Beyond filings.**
- Forecast (see the Forecast section): scenario-based projections with cited assumptions, built on the filing digest and licensed market data.
- Earnings-call transcripts with tone and sentiment analysis.
- Portfolio view across holdings.
- Valuation tools and analyst-estimate comparison, which need licensed market data and consensus estimates.
- Thesis and memo builder, credit analysis and integrations with the tools analysts already use.

The starting coverage is NVDA, TSLA, META and GOOGL (technology), JPM, GS and BAC (banks), and WMT and AMZN (retail). Because nothing is sector-specific, coverage extends to any SEC-listed company.

---

## Setup

Requirements: Python 3.11 or newer, an OpenRouter API key and an SEC identity string.

```
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Create a `.env` file next to `app.py`:

```
OPENROUTER_API_KEY=...
EDGAR_IDENTITY=Your Name your@email.com
LLM_MODEL=<main model name>
```

Keep `.env` out of version control, and rotate any key that has been shared.

Run the app (http://127.0.0.1:7860):

```
python app.py
```

Run the tests (the AI is replaced by stand-ins, so no requests are made):

```
python -m pytest tests_v2 -q
```

---

## Configuration

All settings are environment variables in `.env`, and all have defaults.

| Area | Variables |
|---|---|
| Main model | `LLM_MODEL`, `LLM_BASE_URL`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_DISABLE_REASONING` |
| Per-feature models | `DRIVERS_MODEL`, `CHANGES_MODEL`, `REVIEWER_MODEL` |
| Reply limits | `DRIVERS_MAX_TOKENS`, `CHANGES_MAX_TOKENS`, `WRITER_MAX_TOKENS`, `REVIEWER_MAX_TOKENS`, `PLANNER_MAX_TOKENS`, `PLAN_MAX_TOKENS` |
| Reading size | `DRIVERS_CHUNK_CHARS`, `CHANGES_CHUNK_CHARS`, `MAX_CONTEXT_CHARS`, `EVIDENCE_CHARS` |
| Verification | `DRIVERS_JUDGE` (turn the AI fact check off), `DRIVERS_JUDGE_BATCH` |
| Comparison output | `CHANGES_MAX` (maximum changes per section) |
| Retrieval | `EMBED_MODEL`, `RERANK_MODEL`, `USE_RERANKER`, `RERANK_POOL`, `RERANK_POOL_QUAL`, `RERANK_MAX_LEN`, `DEVICE` |
| Ingestion | `EDGAR_IDENTITY`, `CHECK_INTERVAL_HOURS`, `MIN_FILING_CHARS`, `DATA_DIR`, `PDF_DIR`, `COVERAGE` |
| Agents | `AGENT_MAX_STEPS`, `AGENT_CONTEXT_CHARS`, `WRITER` |
| Reports | `FRAMEWORKS`, `FRAMEWORKS_AI`, `WACC_PERCENT`, `REPORT_CHANGES`, `CHART_NOTES`, `CASES_AI` |
| App | `APP_HOST`, `APP_PORT` |

---

## Project structure

| File | Role |
|---|---|
| `app.py` | Gradio chat app: company box, chat, charts, report download |
| `agents/graph.py` | LangGraph multi-agent flow |
| `agents/tools.py` | Guarded tools used by the agents |
| `model.py` | Configuration, SQLite store, SEC ingestion, section splitting, chunking, embeddings, hybrid retrieval, LLM client, safe calculator |
| `vectorstore.py` | Vector index over the stored chunks (SQLite or Qdrant) |
| `intents.py` | Question profile: numbers or qualitative, which sections to search |
| `companies.py` | Company directory and name resolution for every SEC-listed company |
| `facts.py` | XBRL facts stored per filing and verified against the filing text |
| `metrics.py` | AI-planned metrics, scorecards, peer comparison, metric changes |
| `frameworks.py` | DuPont, ROIC, Altman Z, Beneish M, cash-flow quality |
| `drivers.py` | Reasons behind metric moves, the checked analyst note, shared verification code |
| `metric_charts.py` | Charts that accompany a "why did it change" answer |
| `changes.py` | Filing comparison |
| `report.py` | Performance review and full report (Markdown and Word) |
| `reviewer.py` | Audits AI-written report text against the tables |
| `charts.py` | Plotly and matplotlib charts |
| `eval_set.json`, `eval_checks.py`, `run_eval.py` | Evaluation harness |
| `tests_v2/` | Automated tests |

---

## Quality and evaluation

Quality is measured with a fixed evaluation set (`eval_set.json`) covering technology, banks and retail. Each case runs through the real pipeline and is scored by code-only checks, with no AI judge: figures computed, headline present, written by the AI, sections present, paragraphs cited, citations resolve, numbers supported by the evidence, headline numbers match the computed figures, and no forbidden terms. Each case ends as PASS, WARN or FAIL, so quality can be tracked as the system changes.

The automated test suite covers the verification logic, the section and citation rules, retrieval helpers, reports and the evaluation harness.

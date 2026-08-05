# Medical Evidence Agent

A medical-literature FAQ assistant built with **LangChain + LangGraph**. It chats with you, asks a clarifying question when your query is vague, then searches a **tiered set of authoritative sources** through separate tools and answers with citations.

The source map is implemented as four tiers, each with its own tools. The tier tells the agent what a source is good for and how much weight its answer carries — a Cochrane review, a professional-body guideline, an FDA label, and a FAERS report signal are not interchangeable, so they are not one tool.

## The tiers

### Tier 1 — Primary literature & synthesis

| Tool | Source | Access |
| --- | --- | --- |
| `search_statpearls` | StatPearls (NCBI Bookshelf) | Free full text — the general layer |
| `search_cochrane_reviews` | Cochrane Library | Abstracts via MEDLINE; full reviews are subscription-only |
| `search_pubmed` | PubMed / MEDLINE | Free API, abstracts ingestible |
| `search_landmark_trials` | NEJM, JAMA, Lancet, BMJ, Annals | Paywalled — abstract and link only, never scraped |
| `search_pmc_fulltext` | PubMed Central (OA subset) | Free full text, open-access only |

### Tier 2 — Clinical reference (point-of-care)

| Tool | Source | Access |
| --- | --- | --- |
| `clinical_calculator` | MDCalc tier | Formulas implemented directly from their primary publications |

Twelve validated scores: BMI, Cockcroft-Gault, CKD-EPI 2021, FIB-4, CHA₂DS₂-VASc, HAS-BLED, 10-year ASCVD (Pooled Cohort Equations), CURB-65, Centor/McIsaac, Wells for PE and DVT, and PHQ-9. Each returns the score, its interpretation, a component-by-component breakdown, the caveats, and the citation. Nothing is computed by the model.

UpToDate and DynaMed are the other Tier 2 sources and are **not connected** — both need enterprise licenses. Merck Manual has no API and unclear ingestion terms. All three are reachable as knowledge through `source_directory`.

### Tier 3 — Guidelines (per-vertical protocol packs)

| Tool | Covers |
| --- | --- |
| `search_uspstf` | USPSTF screening and prevention recommendations, with letter grades |
| `search_guidelines` | 16 issuing bodies, optionally scoped to one |

Bodies: USPSTF, CDC, AAFP, AAD (dermatology), AHS/AAN/ICHD-3 (headache), ACC/AHA, ADA, TOS/AACE (GLP-1 and weight), Endocrine Society, ACOG, AUA, IDSA, ACG/AGA, GOLD/GINA, APA, NICE.

Guideline bodies publish PDFs with no common API, so these tools search MEDLINE scoped by guideline publication type and issuing body, then pair every result with the body's official guidelines page. You get the retrieved abstract *and*the canonical link.

### Tier 4 — Drug & formulary data

| Tool | Source | Use |
| --- | --- | --- |
| `normalize_drug_name` | RxNorm | Brand → ingredient, RxCUI, dose forms, misspelling recovery |
| `lookup_drug_label` | DailyMed / openFDA SPL | Indications, contraindications, boxed warnings, dosing |
| `check_drug_approval` | Drugs@FDA | Approval status, sponsor, generic availability |
| `search_adverse_events` | openFDA FAERS | Most-reported post-marketing reactions |

**There is no interaction-checking tool, on purpose.** Production-grade interaction checking needs a Lexicomp or Micromedex license, and interaction checks must not ship on LLM output alone. The label's own interactions section is available through `lookup_drug_label`, explicitly labelled as label text rather than a checked screen, and the agent is instructed to refer interaction questions to a pharmacist. A test asserts no tool named like an interaction checker exists.

### Cross-tier

`source_directory` exposes the source map itself: what is connected, what is cite-only, what is licensed, and where the canonical document lives. This is what lets the agent answer "what does UpToDate say?" honestly — naming it as the authority and linking it, instead of guessing.

```
You> What does UpToDate say about acne treatment?
⏺ source_directory(query="uptodate")
⏺ Answer
  I don't have direct access to UpToDate, as it is a licensed source and not
  connected here. However, UpToDate is considered a gold-standard point-of-care
  synthesis that many physicians trust… https://www.uptodate.com/
```

## Routing

The routing table lives in the system prompt (agent/prompts.py) — the model matches the question shape to the tier that owns it:

| Question shape | Goes to |
| --- | --- |
| "What is X" / "overview of X" | Tier 1 StatPearls |
| "Does treatment A improve outcome B" | Tier 1 Cochrane, then PubMed |
| "What should be done for X" / "first-line for X" | Tier 3 guidelines |
| "Should this person be screened for X" | Tier 3 USPSTF |
| "What is their risk of X" | Tier 2 calculator |
| "Can this patient take X" / dosing / contraindications | Tier 4 label |
| "Is X available as a generic" | Tier 4 Drugs@FDA |
| "What are the side effects of X" | Tier 4 label, then FAERS |
| "Where does your information come from" | `source_directory` |

Tiers combine when a question spans them. Real traces from the agent:

```
"Should a 55-year-old average-risk adult be screened for colorectal cancer?"
  → T3:search_uspstf
    "…grade A for adults 50–75, grade B for 45–49 [USPSTF, 2021]"

"76-year-old woman with AF, heart failure and hypertension — anticoagulate?"
  → T2:clinical_calculator → T3:search_guidelines
    "…CHA₂DS₂-VASc breakdown, then the 2023 ACC/AHA AF guideline"

"Can a patient with an eGFR of 25 take metformin?"
  → T4:lookup_drug_label → T1:search_statpearls
    "…contraindicated below eGFR 30 [FDA label]"
```

## Access terms are enforced, not just documented

Every source carries its access terms in agent/registry.py, and the rules follow from them:

- **ingestible** — free and retrievable into answers (StatPearls, PubMed, PMC, DailyMed, RxNorm, openFDA, most guideline bodies).
- **cite-and-link only** — abstracts and links, never full text (Cochrane, the paywalled journals, ACOG bulletins, Merck Manual).
- **licensed** — not connected, never quoted or paraphrased (UpToDate, DynaMed, Lexicomp/Micromedex).

A test asserts no licensed source claims a tool, and the system prompt is generated from the registry so the two cannot drift apart.

## How it works

A ReAct agent (agent/graph.py): the model reads the tiered tool surface, decides which sources to search, reads what comes back, and synthesizes a cited answer. The system prompt (agent/prompts.py) carries the routing table — which tier answers which question shape — plus the citation and access rules, and is generated from the registry so the prompt and the source map cannot drift apart.

```
question
   │
   ├─▶ model reads the tool surface and the routing rules
   ├─▶ tool calls    StatPearls / guidelines / FDA label / calculator / …
   │                 (each shown live as a card in both front ends)
   ├─▶ read results, search again or escalate tiers if thin
   └─▶ answer        cited inline as [Title (source, year)], streamed
```

Answers are synthesized from retrieved content under prompt rules: cite every claim, respect access limits (licensed sources are named and linked, never quoted), never compute a risk score in the model's head, and refer interaction questions to a pharmacist. There is no automated post-hoc verification layer — citations are prompt-enforced.

Every tool emits the same result-block format, which is what lets the web UI recover source cards and citation chips from any tier's output. See agent/tools/formatting.py — a tool that invents its own layout silently loses its citations.

## Setup

Requires Python 3.9+.

```bash
cd "pubmed faq agent test"
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env         # then edit .env and add your OPENAI_API_KEY
```

No keys are needed for any source. An NCBI API key is optional (raises the rate limit from 3 to 10 req/sec); set `NCBI_API_KEY` and `NCBI_EMAIL` in `.env` if you have one.

## Run

Two front ends, one agent: a web chat and a terminal chat. Both stream the same events (tool calls → results → answer) as the run happens.

### Web UI

```bash
python server.py           # then open http://127.0.0.1:8000
```

A ChatGPT-style chat: conversation sidebar, streaming answers, and the agent's searches shown as expandable cards.

```
┌──────────────┬──────────────────────────────────────────────────────┐
│ + New chat   │              In adults with AF, do DOACs …  ← you    │
│              │                                                      │
│ In adults …  │  ⏺ Answer                        1 tool call · 6.9s  │
│              │  ┌────────────────────────────────────────────────┐  │
│              │  │ ✓ Cochrane  DOACs vs warfarin … 5 results·1.0s │  │  ← click to
│              │  └────────────────────────────────────────────────┘  │    expand
│              │  DOACs lower stroke risk … [Liu et al. (2022)]        │
│              │  RETRIEVED SOURCES                                    │
│              │  (1 Continued vs. interrupted…) (2 Cost-effective…)   │
│ ● gpt-4o     │  ┌────────────────────────────────────────────┬───┐  │
│ ☀ Light mode │  │ Ask about a condition, treatment, or trial… │ ↑ │  │
└──────────────┴──────────────────────────────────────────────────────┘
```

- **Live tool trace** — each search appears as a card the moment the model calls it (spinner → ✓), with its query, result count and timing. Expanding a card shows the retrieved records with links.
- **Streaming answers** with the same color coding as the CLI.
- **Retrieved-source chips** under every answer, from any tier.
- **Conversations** persist in the browser; `Stop` aborts a turn mid-search; dark and light themes.

Memory lives server-side per conversation. If the server restarts, the browser replays the stored transcript once so the thread keeps its context.

`GET /api/health` reports the model, whether the key is loaded, and the tool roster. `POST /api/chat` is the SSE endpoint (`start`, `tool_call`, `tool_result`, `token`, `done`, `error`); `tool_call` carries a `tier` field.

### CLI chat

```bash
python main.py
```

The CLI narrates the run as it happens — a live status line while the model thinks, every tool call with its arguments, what each tool returned, and the answer rendered *as it streams*, color-coded:

```
You> what's the first-line treatment for community-acquired pneumonia?
⠹ Running search_statpearls (2s · ctrl-c to interrupt)      ← live, then replaced by:

⏺ search_statpearls(query="community-acquired pneumonia treatment, outpatient")
  ⎿  3 results · 317 chars · 0.8s
⏺ search_guidelines(query="community-acquired pneumonia treatment", body="idsa")
  ⎿  2 results · 4,102 chars · 1.1s

⏺ Answer
  First-line therapy                              ← heading, bold cyan
  For previously healthy outpatients, guidelines recommend amoxicillin 1 g TID
  or doxycycline [Community-Acquired Pneumonia (StatPearls, 2024)].
  • Amoxicillin: clinical cure in 93% of patients (p<0.01)
  This is not medical advice; consult a qualified clinician.
  Sources
  ────────────────────────────
  • Community-Acquired Pneumonia — https://www.ncbi.nlm.nih.gov/books/NBK430749/

(2 tool calls · 7.8s)
```

Commands inside the chat: `/new` resets the conversation, `/colors` prints the color legend, `/verbose` toggles raw tool output, `/exit` quits.

Flags: `--verbose` starts with raw tool output on; `--no-color` (or `NO_COLOR=1`) disables ANSI styling. Color, wrapping and the spinner switch off automatically when output is piped or redirected.

### Color legend

Type `/colors` in the chat to print this legend at any time.

| Element | Color | Meaning |
| --- | --- | --- |
| `⏺ tool_name(args)` | cyan + bold | tool call the model made |
| `⎿ 5 results · 1.0s` | green | tool returned data |
| `⎿ search failed` | yellow | tool returned nothing, or errored |
| `⏺ Answer` | green | evidence-backed answer follows |
| `⏺ Needs more detail` | yellow | the agent is asking *you* a clarifying question |
| Headings | bold cyan | markdown section headings |
| `•` / `1.` | cyan | list markers |
| `[Title (source, 2024)]` | magenta | inline citation |
| `https://…` | blue underline | source link |
| `93%`, `p<0.01` | green | statistics and effect sizes |
| "consult a clinician" | yellow italic | safety language |
| `(2 tool calls · 7.8s)` | grey | turn footer |

**LangGraph Studio / dev server** (optional): the repo ships a `langgraph.json`, so you can also run `langgraph dev` and open the graph in Studio.

## Verify it works

```bash
python tests/test_tiers.py     # offline — tool registry, calculators, access terms
python tests/test_parsing.py   # offline — E-utilities response parsing
python tests/test_render.py    # offline — streaming CLI renderer
python tests/test_web.py       # offline — SSE contract with a fake agent
node   tests/test_markdown.mjs # offline — browser markdown renderer

python tests/live_check.py                # live — every tier, real APIs, no OpenAI key
```

### The regression suite

`test_tiers.py` checks the calculators against published reference values (the ACC/AHA reference case for ASCVD, and so on), because a wrong risk score looks exactly like a right one.

`live_check.py` invokes every tool the way the agent does and reports whether each returned citable records.

## Layout

```
pubmed-faq-agent/
├── agent/
│   ├── registry.py       # the source map as data: access terms, priorities, bodies
│   ├── ncbi.py           # Tier 1 & 3 client — E-utilities + Bookshelf full text
│   ├── drugs.py          # Tier 4 client — RxNorm, DailyMed/openFDA, Drugs@FDA, FAERS
│   ├── calculators.py    # Tier 2 — validated scores from published formulas
│   │
│   ├── tools/
│   │   ├── __init__.py           # assembles ALL_TOOLS, TOOL_LABELS, TOOL_TIERS
│   │   ├── formatting.py         # the shared result-block format + its parser
│   │   ├── tier1_literature.py   # StatPearls, Cochrane, PubMed, journals, PMC
│   │   ├── tier2_reference.py    # clinical_calculator
│   │   ├── tier3_guidelines.py   # search_guidelines, search_uspstf
│   │   ├── tier4_drugs.py        # RxNorm, label, approval, adverse events
│   │   └── directory.py          # source_directory (cross-tier)
│   ├── prompts.py        # system prompt: tiers, routing table, citation rules
│   ├── graph.py          # entry points: build_agent() → the ReAct agent
│   ├── streaming.py      # LangGraph stream → tool_call/tool_result/token events
│   ├── cli_ui.py         # terminal UI: spinner, tool trace, colors, legend
│   └── render.py         # streaming markdown renderer for the answer body
├── main.py               # CLI chat REPL
├── server.py             # FastAPI backend: SSE chat endpoint + static web UI
├── web/                  # chat shell, theme, markdown renderer, SSE client
├── tests/
│   ├── test_tiers.py     # offline — registry, calculators, result-block contract
│   ├── test_parsing.py   # offline — E-utilities parsing
│   ├── test_render.py    # offline — CLI renderer
│   ├── test_web.py       # offline — SSE/API with a fake agent
│   ├── test_markdown.mjs # offline — browser renderer (node)
│   └── live_check.py     # live — every tier against real APIs
├── requirements.txt
├── langgraph.json        # for `langgraph dev` / Studio
└── .env.example
```

## Extending

**Add a source to an existing tier**

1. Add a `Source` (or `GuidelineBody`) to agent/registry.pywith its access terms and official URL.
2. Write the client call in `ncbi.py`, `drugs.py`, or a new client module.
3. Add the `@tool` to the matching `agent/tools/tierN_*.py`, and list it in that module's `TOOLS` and `LABELS`.

It is picked up by `ALL_TOOLS`, `TOOL_LABELS`, `TOOL_TIERS`, the system prompt, and `source_directory` automatically. Start the docstring with `TIER N —`; `test_tiers.py` enforces it.

**Add a guideline vertical** — one `GuidelineBody` entry in the registry. The `pubmed` field is the search fragment that scopes MEDLINE to that body. Nothing else changes.

**Add a calculator** — write a `_compute` function and register a `Calculator`in agent/calculators.py. The tool discovers its inputs from the spec, so `clinical_calculator` documents it without edits. Add a reference case to `REFERENCE_CASES` in `test_tiers.py`.

**License a Tier 2 source** — when an UpToDate or DynaMed agreement lands, change its `access` to `INGESTIBLE`, add the authenticated client, and point its `tool` field at the new tool. The prompt's "do not quote these" list is generated from `access`, so it updates itself.

**Switch model/provider** — change `OPENAI_MODEL`, or edit `build_model()` in agent/graph.py.

**Persist conversations** — swap `MemorySaver` for a SQLite/Postgres checkpointer.

## Known limits

- **Guideline coverage is MEDLINE-mediated.** Bodies publish PDFs on their own sites; only what is indexed in MEDLINE is retrievable. The official guidelines page is always returned alongside so nothing is asserted from a gap.
- **FAERS counts are not rates.** Spontaneous reports have no denominator. The tool says so in its output and the prompt forbids converting them to percentages.
- **The ASCVD Pooled Cohort Equations take race as an input**, a known limitation of the 2013 equations. The calculator surfaces this caveat and points at the 2023 PREVENT equations.
- **Cochrane and the major journals are abstract-only.** The agent is told never to imply it read the full text.
- **Some questions still end in an honest refusal.** "What are the latest COVID vaccine recommendations?" is answered by an ACIP schedule that is not in MEDLINE, so after exhausting the chain the system says it could not retrieve the current recommendation rather than reciting a stale one. That is the designed outcome, not a bug — but it is a coverage gap that a CDC ingestion job (or a licensed point-of-care source) would close.
- **Reranking is lexical (BM25 + title precision), not semantic.** It is deterministic and testable offline, which is why it was chosen, but it matches on words rather than meaning. An embedding reranker would improve recall on paraphrased questions.

## Disclaimer

This tool summarizes published evidence; it is **not medical advice**. For decisions about individual 

patient care, consult a qualified clinician.

TODO : \
- rate limit \
- 
# Search client — codebase findings

Investigation of the repository at `/Users/kevinpatel/Documents/pubmed faq agent test`
ahead of designing an "expertise layer" for the Curie intake-to-plan pipeline.

**Scope note, read this first.** This repository is *not* the Curie orchestrator. It is
a standalone, single-agent medical-literature FAQ assistant: ~7,500 lines, 4 tool tiers,
two front ends (CLI and a FastAPI/SSE web chat), no database, no persistence beyond
process memory and browser `localStorage`. Nothing resembling an intake → routing →
diagnostic → assessment → plan → formulary → safety layered orchestrator exists here.
Several questions in the brief (session state object, layer state machine, audit-log
table, physician-review handoff) have the answer **not found** for that reason, and they
are marked as such rather than approximated from adjacent code.

The repository also has **no commits** — `git log` reports `your current branch 'main'
does not have any commits yet`. Everything is staged but unversioned.

---

## 1. Existing HTTP / external-call infrastructure

### Shared HTTP client / base class

**No shared client, base class, or wrapper across the codebase.** There are two
*independent, duplicated* private helpers, one per client module:

| Helper | Location | Serves |
| --- | --- | --- |
| `_get(endpoint, params, timeout=30)` | [agent/ncbi.py:59-69](agent/ncbi.py#L59-L69) | NCBI E-utilities only (Tiers 1 & 3) |
| `_get_json(url, params, timeout=30)` | [agent/drugs.py:52-64](agent/drugs.py#L52-L64) | RxNav, openFDA, DailyMed (Tier 4) |

They do not share code. Each has its own module-level throttle state, its own exception
type, and its own error semantics. A third call path bypasses both helpers entirely:
the Bookshelf HTML scrape at [agent/ncbi.py:313-324](agent/ncbi.py#L313-L324) calls
`requests.get` directly (it does call `_throttle()` first, at line 313, but does not go
through `_get`).

### HTTP library — sync `requests`, everywhere

`requests` is the only HTTP library used for outbound calls:
[agent/ncbi.py:21](agent/ncbi.py#L21), [agent/drugs.py:26](agent/drugs.py#L26).
Pinned as `requests>=2.31.0` in [requirements.txt:4](requirements.txt#L4); installed
version is `requests==2.32.5`.

**All outbound calls are synchronous and blocking.** There is no `httpx`, `aiohttp`, or
async client anywhere in `agent/`. `httpx==0.28.1` *is* present in `.venv` but only as a
transitive dependency of `openai`/`fastapi` — it is not imported by any file in this
repository.

The only `async def` functions in the entire repo are in [server.py](server.py) — five
of them, all FastAPI route/streaming plumbing ([server.py:110](server.py#L110),
[139](server.py#L139), [183](server.py#L183), [196](server.py#L196),
[207](server.py#L207)). Nothing under `agent/` is async.

### Retry, backoff, timeout, circuit breaker

**No retry, no backoff, no circuit breaker exists.** A grep for
`retry|backoff|circuit|tenacity` across `agent/`, `server.py`, and `main.py` returns only
three hits, none of which are retry infrastructure:

- [agent/prompts.py:106](agent/prompts.py#L106) — prose in the system prompt telling the
  *model* to retry a search with different terms.
- [agent/tools/tier3_guidelines.py:92-96](agent/tools/tier3_guidelines.py#L92-L96) — a
  single hand-written semantic fallback: if the guideline-publication-type search returns
  nothing, re-search without the type filter. This is a query fallback, not a transport retry.
- [agent/tools/tier4_drugs.py:117](agent/tools/tier4_drugs.py#L117) — a string of advice
  returned to the model.

`tenacity==9.1.2` is installed in `.venv` but is a transitive dependency of `langchain-core`
and is not imported by any file here.

**Timeouts** are the only resilience control present, hardcoded as a default argument in
each helper: `timeout: int = 30` at [agent/ncbi.py:59](agent/ncbi.py#L59),
[agent/drugs.py:52](agent/drugs.py#L52), and `timeout=30` at
[agent/ncbi.py:317](agent/ncbi.py#L317). No caller ever overrides it. There is no
connect/read split and no configuration hook — it is not env-driven.

On failure, both helpers convert the exception and stop:
`NCBIError` at [agent/ncbi.py:37-38](agent/ncbi.py#L37-L38), raised at
[agent/ncbi.py:67-68](agent/ncbi.py#L67-L68); `DrugDataError` at
[agent/drugs.py:39-40](agent/drugs.py#L39-L40), raised at
[agent/drugs.py:61-64](agent/drugs.py#L61-L64). Each tool wrapper catches its module's
error and returns a human-readable string to the model — e.g.
[agent/tools/tier1_literature.py:30-33](agent/tools/tier1_literature.py#L30-L33). A failed
search therefore surfaces as tool *text*, never as a raised exception into the graph.

### Rate limiting — per-process only, two independent limiters

Both limiters are the same shape: a module-global timestamp plus a `threading.Lock`,
enforcing a minimum interval by sleeping the calling thread.

**NCBI** — [agent/ncbi.py:31-47](agent/ncbi.py#L31-L47):

```python
_HAS_KEY = bool(API_KEY)
_MIN_INTERVAL = 1.0 / (9 if _HAS_KEY else 2.5)   # line 32
_lock = threading.Lock()
_last_call = 0.0

def _throttle() -> None:
    global _last_call
    with _lock:
        wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
```

So 2.5 req/s without an NCBI key, 9 req/s with one — deliberately under NCBI's published
3/s and 10/s ceilings ([agent/ncbi.py:8](agent/ncbi.py#L8) documents the limits).

**Drug APIs** — [agent/drugs.py:33-49](agent/drugs.py#L33-L49): identical structure with
`_MIN_INTERVAL = 0.3` (line 34), i.e. ~3.3 req/s, against openFDA's documented 240 req/min.

**This is per-process and in-memory.** There is no Redis, no distributed limiter, no
shared token bucket — a grep for `redis` across the repo returns nothing. Two server
processes would each get a full quota and could jointly exceed NCBI's limit. Note also
that the two limiters are independent: a burst of Tier 1 and Tier 4 calls throttles
against separate clocks.

`README.md:321-323` carries an unfinished `TODO : \ - rate limit \` at the end of the
file, which suggests the author considered the current limiter provisional.

### Caching — one dict, one purpose, unbounded

The only cache in the codebase:

```python
_book_page_cache: dict[str, tuple[str, str]] = {}   # agent/ncbi.py:289
```

Read at [agent/ncbi.py:310-311](agent/ncbi.py#L310-L311), written at
[agent/ncbi.py:350](agent/ncbi.py#L350) (and at line 323 on fetch failure, caching the
empty result). It memoizes Bookshelf/StatPearls chapter HTML keyed by NBK accession.

Characteristics, all of which matter for a new client:
- **Backend:** a plain module-level Python dict. No Redis, no disk, no `functools.lru_cache`.
- **TTL:** none. There is no TTL convention in this codebase to follow. Entries live for
  the life of the process.
- **Eviction:** none. Unbounded growth.
- **Scope:** process-local, and *not* thread-safe (the `_lock` guards the throttle, not
  the cache).
- **Rationale**, per the docstring at [agent/ncbi.py:307-309](agent/ncbi.py#L307-L309):
  one question often matches several section headings of the same chapter.

Nothing else is cached — not PubMed searches, not drug labels, not FAERS counts.

### Response-size clamping (adjacent, and load-bearing)

Not a cache, but the one existing control over payload size into the model:
`MAX_RECORD_CHARS = 4000` at [agent/tools/formatting.py:34](agent/tools/formatting.py#L34),
applied by `_clip` at [agent/tools/formatting.py:37-40](agent/tools/formatting.py#L37-L40).
The comment at lines 30-34 explains why: a StatPearls chapter is tens of thousands of
characters and five of them in one result set exceeds the model's per-minute token limit
*outright* — the request fails rather than degrades. There are also per-fetch caps:
`max_chars: int = 6000` for PMC full text ([agent/ncbi.py:190](agent/ncbi.py#L190)),
`40000` for Bookshelf pages ([agent/ncbi.py:301](agent/ncbi.py#L301)), `1500` per label
section ([agent/drugs.py:224](agent/drugs.py#L224)), and `MAX_TOOL_PREVIEW = 4000` for
what the browser receives ([server.py:43](server.py#L43)).

---

## 2. Existing search and retrieval code

### Grep results for the requested terms

| Term | Found? | Where |
| --- | --- | --- |
| `pubmed` | **Yes, extensively** | [agent/ncbi.py](agent/ncbi.py), [agent/tools/tier1_literature.py](agent/tools/tier1_literature.py), [agent/tools/tier3_guidelines.py](agent/tools/tier3_guidelines.py), [agent/registry.py](agent/registry.py) |
| `eutils` | **Yes** | [agent/ncbi.py:23](agent/ncbi.py#L23) — `EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"` |
| `ncbi` | **Yes** | [agent/ncbi.py](agent/ncbi.py) entire module |
| `entrez` | **Yes**, in the base URL only | [agent/ncbi.py:23](agent/ncbi.py#L23) |
| `europepmc` | **Not found** | — |
| `retriever` | **Not found** | — |
| `rag` | **Not found** | — |
| `embedding` | **Not found** | — |
| `vector` | **Not found** | — |
| `chroma` | **Not found** | — |
| `pgvector` | **Not found** | — |
| `pinecone` | **Not found** | — |
| `weaviate` | **Not found** | — |
| `qdrant` | **Not found** | — |

There is **no vector store, no embedding model, no chunking, no RAG pipeline, and no
local corpus of any kind.** No abandoned or half-built retrieval code was found — the
absence is clean, not vestigial. The README states this directly at
[README.md:313](README.md#L313): "Reranking is lexical (BM25 + title precision), not
semantic." Note that this claim is itself **not fully substantiated by the code**: see
Open Questions.

Consequently there is **no chunk schema and no per-chunk metadata** to conform to. The
closest analogue is the `Article` dataclass (below), which is a whole-record, not a
chunk.

### What retrieval *does* exist

Everything is live remote-API search against NCBI E-utilities and the FDA/NLM APIs. No
local index.

**The E-utilities layer** — [agent/ncbi.py](agent/ncbi.py), 518 lines, all used:

- Core ops: `esearch` ([104-114](agent/ncbi.py#L104-L114)),
  `esummary` ([117-123](agent/ncbi.py#L117-L123)),
  `fetch_pubmed_abstracts` ([141-187](agent/ncbi.py#L141-L187), parses PubMed XML),
  `fetch_pmc_fulltext` ([190-236](agent/ncbi.py#L190-L236), parses JATS XML),
  `fetch_bookshelf_page` ([301-351](agent/ncbi.py#L301-L351), scrapes HTML via a custom
  `HTMLParser` subclass at [239-275](agent/ncbi.py#L239-L275)),
  `fetch_book_excerpts` ([358-429](agent/ncbi.py#L358-L429)).
- High-level search helpers: `search_pubmed` ([435](agent/ncbi.py#L435)),
  `search_pmc` ([440](agent/ncbi.py#L440)), `search_statpearls` ([447](agent/ncbi.py#L447)),
  `search_cochrane` ([471](agent/ncbi.py#L471)),
  `search_landmark_journals` ([478](agent/ncbi.py#L478)),
  `search_guidelines` ([485-502](agent/ncbi.py#L485-L502)),
  `search_body_publications` ([505-518](agent/ncbi.py#L505-L518)).

Query scoping is done with MEDLINE field-tag string fragments, not a query builder:
`COCHRANE_TA` ([456](agent/ncbi.py#L456)), `LANDMARK_TA` ([459-462](agent/ncbi.py#L459-L462)),
`GUIDELINE_PT` ([465-468](agent/ncbi.py#L465-L468)), and one `pubmed=` fragment per
guideline body in the registry.

**The retrieved-record type** — the nearest thing to a document schema:

```python
@dataclass
class Article:                       # agent/ncbi.py:75-98
    uid: str
    title: str
    source: str = ""          # journal / book
    pubdate: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    url: str = ""
    db: str = "pubmed"
    pub_types: list[str] = field(default_factory=list)
```

`pub_types` carries MEDLINE publication types and exists specifically so evidence grading
reads the record rather than guessing from the title
([agent/ncbi.py:85-88](agent/ncbi.py#L85-L88)). **It is populated only by
`fetch_pubmed_abstracts` ([171-173](agent/ncbi.py#L171-L173)) and is never read anywhere
else in the codebase** — no ranking or filtering consumes it. It is plumbed but unused.

**The tier-agnostic record type** used by non-E-utilities tiers:

```python
@dataclass
class Record:                        # agent/tools/formatting.py:43-57
    title: str
    meta: str = ""
    body: str = ""
    url: str = ""
```

**Tier 4 drug clients** — [agent/drugs.py](agent/drugs.py), 426 lines, all used:
`normalize_drug` ([115-154](agent/drugs.py#L115-L154), RxNorm with approximate-match and
spelling-suggestion fallbacks), `fetch_drug_label` ([223-281](agent/drugs.py#L223-L281)),
`fetch_approvals` ([313-360](agent/drugs.py#L313-L360)),
`fetch_adverse_events` ([378-426](agent/drugs.py#L378-L426)).

`fetch_drug_label` contains the codebase's **only ranking function** —
`score(rec)` at [agent/drugs.py:260-278](agent/drugs.py#L260-L278), a tuple-sort
preferring single-ingredient exact matches with fuller label bodies. It is lexical and
heuristic, not lexical *retrieval* ranking.

### Is any of it imported / used?

Yes — everything above is live and reachable. The import chain is
`main.py` / `server.py` → `agent.graph.build_agent` → `agent.tools.ALL_TOOLS` →
the four tier modules → `agent.ncbi` / `agent.drugs` / `agent.calculators`. Every tool in
`ALL_TOOLS` is exercised by [tests/live_check.py:27-50](tests/live_check.py#L27-L50).
No dead search module was found.

---

## 3. LLM / agent framework

### Framework — LangGraph, with the prebuilt ReAct agent

**Manifest** ([requirements.txt:1-5](requirements.txt#L1-L5)):

```
langgraph>=0.2.60
langchain-core>=0.3.30
langchain-openai>=0.2.14
requests>=2.31.0
python-dotenv>=1.0.1
```

**There is no lockfile** — no `poetry.lock`, `Pipfile.lock`, `requirements.lock`, `uv.lock`,
or `pyproject.toml`. The brief asks for lockfile versions; the honest answer is that the
project does not pin. The nearest ground truth is what is actually installed in the
committed-out `.venv` (`.venv/` is gitignored at [.gitignore:19](.gitignore#L19)):

| Package | Installed in `.venv` |
| --- | --- |
| `langgraph` | **0.6.11** |
| `langgraph-checkpoint` | 2.1.2 |
| `langgraph-prebuilt` | 0.6.5 |
| `langgraph-sdk` | 0.2.9 |
| `langchain-core` | **0.3.86** |
| `langchain-openai` | 0.3.35 |
| `langsmith` | 0.4.37 (transitive) |
| `openai` | 2.48.0 |
| `pydantic` | **2.13.4** (v2) |
| `fastapi` | 0.128.8 |
| `uvicorn` | 0.39.0 |
| `requests` | 2.32.5 |
| `httpx` | 0.28.1 (transitive, unused here) |
| `tenacity` | 9.1.2 (transitive, unused here) |
| **Python** | **3.9.6** |

No LlamaIndex. No custom orchestration layer. The whole graph is four lines:

```python
def build_agent(checkpointer: MemorySaver | None = None):   # agent/graph.py:33-43
    return create_react_agent(
        build_model(), tools=ALL_TOOLS, prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
```

That is `langgraph.prebuilt.create_react_agent`
([agent/graph.py:16](agent/graph.py#L16)) — a stock agent/tools loop. There is no custom
`StateGraph`, no node definitions, no conditional edges, no subgraphs anywhere in the
repository.

### How tools are defined and registered — one complete example

The pattern is: LangChain `@tool` decorator, signature-and-docstring derived schema,
manual listing in a per-module `TOOLS` list, automatic assembly at the package level.

**Step 1 — the decorated function.** Schema comes from the type hints; the description the
model reads is the docstring verbatim.
[agent/tools/tier1_literature.py:37-55](agent/tools/tier1_literature.py#L37-L55):

```python
@tool
def search_pubmed(query: str, max_results: int = 5) -> str:
    """TIER 1 — PubMed/MEDLINE. Abstract-level evidence from the primary
    literature: clinical trials, cohort studies, meta-analyses.

    Use for specific clinical questions of the form "does A improve B in
    population C". Prefer specific queries; PubMed field tags and MeSH terms
    work here (e.g. "hypertension[Title] AND 2023:2025[dp]",
    "metformin[MeSH] AND randomized controlled trial[pt]").

    Args:
        query: The PubMed search query (keywords, MeSH terms, or field tags).
        max_results: How many articles to return (1-10). Default 5.
    """
    try:
        results = ncbi.search_pubmed(query, max_results=clamp(max_results, 1, 10, 5))
    except ncbi.NCBIError as exc:
        return f"PubMed search failed: {exc}"
    return format_articles(results, f"No PubMed results found for: {query!r}")
```

Three conventions are visible and enforced elsewhere:
- The docstring **must** begin `TIER N —` — asserted by
  [tests/test_tiers.py:52-58](tests/test_tiers.py#L52-L58).
- Every tool returns `str`, never a structured object. **No tool in this codebase returns
  anything but a string.**
- Model-supplied numbers are coerced through `clamp(value, lo, hi, default)`
  ([agent/tools/formatting.py:111-116](agent/tools/formatting.py#L111-L116)) because
  "LLMs pass strings and nulls".

**Step 2 — module-level registration**, hand-maintained.
[agent/tools/tier1_literature.py:136-150](agent/tools/tier1_literature.py#L136-L150):

```python
TOOLS = [
    search_statpearls, search_pubmed, search_cochrane_reviews,
    search_landmark_trials, search_pmc_fulltext,
]
LABELS = {
    "search_statpearls": "StatPearls",
    "search_pubmed": "PubMed",
    ...
}
```

**Step 3 — package assembly.**
[agent/tools/__init__.py:31-52](agent/tools/__init__.py#L31-L52) concatenates the tier
modules into `ALL_TOOLS` (ordered by tier, so the model sees the escalation path first),
merges `LABELS` into `TOOL_LABELS`, and derives `TOOL_TIERS` (`0` = cross-tier).

**Step 4 — the prompt.** `SYSTEM_PROMPT`
([agent/prompts.py:24-146](agent/prompts.py#L24-L146)) is an f-string generated partly
from the registry — `_guideline_body_lines()` ([13-16](agent/prompts.py#L13-L16)) and
`_licensed_lines()` ([19-21](agent/prompts.py#L19-L21)) — so the prompt cannot drift from
the source map. But the tool names and the routing table at
[agent/prompts.py:33-82](agent/prompts.py#L33-L82) are **hand-written**, and a test
enforces the coupling: [tests/test_tiers.py:98-108](tests/test_tiers.py#L98-L108) asserts
every tool name and every guideline-body key appears in the prompt string.

**Step 5 — the result wire format.** Every tool renders through
`format_records` / `format_articles`
([agent/tools/formatting.py:60-74](agent/tools/formatting.py#L60-L74)) into a single
shared block format, documented at
[agent/tools/formatting.py:1-18](agent/tools/formatting.py#L1-L18):

```
### Result 1
**Title**
meta line — authors, source, date
<blank>
body text
https://url
```

separated by `RESULT_SEP = "\n\n---\n\n"`
([agent/tools/formatting.py:26](agent/tools/formatting.py#L26)). The inverse,
`parse_result_blocks` ([77-108](agent/tools/formatting.py#L77-L108)), reconstructs
`{title, meta, url, snippet}` dicts from the tool's *own output text* — this is how the
web UI draws source cards. **This is a hard contract**: a tool that invents its own layout
silently loses its citations in the UI. Round-tripping is asserted at
[tests/test_tiers.py:228-262](tests/test_tiers.py#L228-L262).

### LangSmith — installed but not wired up

**Not configured.** `langsmith==0.4.37` is present in `.venv` purely as a transitive
dependency of `langchain-core`. A grep for `LANGCHAIN_`, `LANGSMITH`, `tracing`, or
`LANGCHAIN_TRACING_V2` across every `.py`, `.json`, and `.env*` file returns **zero hits**.

- No tracing initialization anywhere.
- No project name set.
- No environment gate.
- [.env.example](.env.example) (13 lines) contains only OpenAI and NCBI variables — no
  LangSmith keys.

Tracing would be *implicitly* available if `LANGCHAIN_TRACING_V2` were set in the ambient
environment, since LangChain reads it internally, but nothing in this repository sets,
documents, or gates it.

### Provider abstraction — none

There is no provider abstraction layer. `ChatOpenAI` is constructed directly:

```python
def build_model() -> ChatOpenAI:                      # agent/graph.py:22-30
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatOpenAI(model=model_name, temperature=temperature)
```

`langchain_openai.ChatOpenAI` is the sole model class ([agent/graph.py:14](agent/graph.py#L14)).
No Anthropic, no Gemini, no router, no fallback. The seam LangChain gives you for free
(swap the `ChatModel` instance) is the only seam that exists — the README calls this out
at [README.md:302](README.md#L302): "Switch model/provider — change `OPENAI_MODEL`, or
edit `build_model()`."

---

## 4. Orchestrator and state

### Layer state machine — **not found**

There is **no layered orchestrator in this repository.** No intake, routing, diagnostic,
assessment, plan, formulary, or safety layer. No state machine, no layer-completion
signal, no handoff protocol, no physician-review terminal step. A grep for those layer
names across the codebase returns nothing structural.

What exists instead is the stock ReAct loop
([agent/graph.py:40-43](agent/graph.py#L40-L43)): the model either emits tool calls or
emits a final answer, and `create_react_agent` alternates `agent` → `tools` → `agent`
until no tool calls remain. The two node names are visible in the test fake at
[tests/test_web.py:71-74](tests/test_web.py#L71-L74) (`"agent"` and `"tools"`).

The nearest thing to "routing" is **prompt-level, not code-level**: the routing table at
[agent/prompts.py:70-82](agent/prompts.py#L70-L82) is a markdown table the model reads to
decide which tier owns a question shape. There is no router node, no classifier, no
deterministic dispatch.

### Session state object — **no custom state type**

There is no `SessionState`, no `TypedDict`, no custom graph state schema defined anywhere.
The graph uses `create_react_agent`'s built-in state, which is `{"messages": [...]}` —
LangGraph's `MessagesState` — and the code only ever touches the `messages` key:

- Invocation payload: `{"messages": [HumanMessage(content=user_text)]}` at
  [main.py:51](main.py#L51) and [server.py:156](server.py#L156).
- State inspection: `(state.values or {}).get("messages")` at
  [server.py:88](server.py#L88).
- Stream consumption: `update.get("messages") or []` at
  [agent/streaming.py:52](agent/streaming.py#L52).

**Session identity** is a bare `thread_id` string, passed through LangGraph's
`configurable`:

```python
config = {"configurable": {"thread_id": thread_id}}   # main.py:48, server.py:145
```

Generated as `uuid.uuid4().hex` at [main.py:84](main.py#L84) (CLI, one per REPL session,
reset by `/new` at [main.py:98-101](main.py#L98-L101)) and as a Pydantic
`default_factory` at [server.py:73](server.py#L73) (web).

**Persistence is `MemorySaver` only** — LangGraph's in-process, non-durable checkpointer:
[server.py:47](server.py#L47), [main.py:78](main.py#L78),
[agent/graph.py:48](agent/graph.py#L48). It dies with the process. The workaround is a
client-side replay: the browser stores its own transcript in `localStorage`
([web/app.js:63-71](web/app.js#L63-L71)) and re-seeds an unknown thread on the server via
`ChatRequest.history` ([server.py:76](server.py#L76),
[server.py:91-101](server.py#L91-L101), [server.py:147-148](server.py#L147-L148)), bounded
to the last 20 turns ([server.py:93](server.py#L93)).

### Structured-output validation — Pydantic v2, but only at the HTTP edge

**Pydantic v2** (`pydantic==2.13.4`). It is used in exactly one place — the FastAPI
request models in [server.py:66-76](server.py#L66-L76):

```python
class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    history: list[Turn] = Field(default_factory=list)
```

That is the complete Pydantic surface of the repository.

**Everywhere else, the codebase uses plain `dataclass`, not Pydantic.** All domain types
are dataclasses: `Article` ([agent/ncbi.py:75-98](agent/ncbi.py#L75-L98)),
`Record` ([agent/tools/formatting.py:43-57](agent/tools/formatting.py#L43-L57)),
`Source` and `GuidelineBody` — both `frozen=True` —
([agent/registry.py:25-35](agent/registry.py#L25-L35),
[agent/registry.py:155-166](agent/registry.py#L155-L166)),
`DrugConcept`, `DrugLabel`, `Approval`, `AdverseEvents`
([agent/drugs.py:84-99](agent/drugs.py#L84-L99),
[176-196](agent/drugs.py#L176-L196), [287-310](agent/drugs.py#L287-L310),
[366-375](agent/drugs.py#L366-L375)), and `Input`/`Result`/`Calculator`
([agent/calculators.py:25-61](agent/calculators.py#L25-L61)).

**No LLM output is ever validated against a schema.** No `with_structured_output`, no
JSON mode, no output parser, no JSON Schema. The model's answer is free-form markdown, and
citation discipline is enforced only by prompt instruction — the README states this
plainly at [README.md:120](README.md#L120): "There is no automated post-hoc verification
layer — citations are prompt-enforced."

The one place a schema-like contract *is* enforced is tool **input**: the calculator input
spec ([agent/calculators.py:25-42](agent/calculators.py#L25-L42)) with hand-written
coercion (`_num`, `_bool`, `_choice`, `coerce` at
[agent/calculators.py:71-128](agent/calculators.py#L71-L128)). It is worth reading as the
codebase's model of how to handle untrusted LLM-supplied values — notably
[agent/calculators.py:85-92](agent/calculators.py#L85-L92), where a missing boolean raises
rather than defaulting to `False`, because a silently dropped risk factor produces a lower
score that "looks exactly like a correct one."

Representative schema, the closest thing to one here:

```python
@dataclass(frozen=True)
class Input:                         # agent/calculators.py:25-42
    key: str
    kind: str                # "number" | "bool" | "choice"
    description: str
    unit: str = ""
    choices: tuple[str, ...] = ()
    lo: Optional[float] = None
    hi: Optional[float] = None
```

### Where a new layer or tool would be inserted

For a **new tool in the existing tier structure** the integration point is well-defined
and documented at [README.md:288-294](README.md#L288-L294) and
[agent/tools/__init__.py:13-15](agent/tools/__init__.py#L13-L15). Four edits:

1. Add a `Source` (or `GuidelineBody`) to [agent/registry.py](agent/registry.py) with its
   `access` term and canonical URL — e.g. DynaMed already sits there as `LICENSED` at
   [agent/registry.py:141-149](agent/registry.py#L141-L149) awaiting a license.
2. Write the client call in a module alongside [agent/ncbi.py](agent/ncbi.py) /
   [agent/drugs.py](agent/drugs.py).
3. Add the `@tool` to the matching `agent/tools/tierN_*.py`, docstring starting
   `TIER N —`, returning a string built by `format_records`.
4. List it in that module's `TOOLS` and `LABELS`.

`ALL_TOOLS`, `TOOL_LABELS`, `TOOL_TIERS`, the system prompt, and `source_directory` pick
it up automatically ([agent/tools/__init__.py:31-52](agent/tools/__init__.py#L31-L52)).

For **DynaMed specifically**, the README documents the intended path at
[README.md:300-301](README.md#L300-L301): flip its `access` to `INGESTIBLE`, add the
authenticated client, and point its `tool` field at the new tool — the prompt's
"do not quote these" list regenerates itself from `access`.

For a **new orchestration layer**, there is no insertion point, because there is no
orchestrator. `build_agent` ([agent/graph.py:33-43](agent/graph.py#L33-L43)) would have to
be replaced with a hand-built `StateGraph`; every consumer calls it —
[main.py:78](main.py#L78), [server.py:57](server.py#L57),
[agent/graph.py:48](agent/graph.py#L48) (Studio entry point registered in
[langgraph.json:4](langgraph.json#L4)).

A second, subtler integration point: **[agent/streaming.py:31-93](agent/streaming.py#L31-L93)**
is the single translator from LangGraph's native stream to the `tool_call` / `tool_result`
/ `token` event vocabulary both front ends render. Any new node type or event a new layer
emits must be mapped here or it is invisible to both UIs.

---

## 5. Logging and observability

### Logging library — **none**

**There is no logging in this codebase.** A grep for `import logging` across every Python
file returns **zero hits**. No `logging`, no `structlog`, no `loguru`, no logger
configuration, no log levels, no handlers, no formatters. Nothing structured, nothing plain.

Output is `print()` to the terminal, for humans:
- The CLI renderer, [agent/cli_ui.py](agent/cli_ui.py) (432 lines) — an ANSI console with
  a spinner, color legend, and tool trace. `summarize_tool_result`
  ([agent/cli_ui.py:222-240](agent/cli_ui.py#L222-L240)) condenses a tool's output into
  one status line and a success boolean, and is reused by the server via
  [agent/streaming.py:27](agent/streaming.py#L27).
- [server.py:219](server.py#L219) prints a startup banner; uvicorn runs at
  `log_level="warning"` ([server.py:220](server.py#L220)).
- Test files print progress.

### Correlation / trace / session ID

There **is** a session identifier — `thread_id` — but it is **not threaded through calls**
and never reaches the HTTP layer.

Its propagation stops at the graph boundary:
[main.py:48](main.py#L48) / [server.py:145](server.py#L145) put it in
`config["configurable"]["thread_id"]`, LangGraph uses it to key the checkpointer, and
`server.py` echoes it back in the `start` SSE event
([server.py:154](server.py#L154)). Neither `ncbi._get`
([agent/ncbi.py:59](agent/ncbi.py#L59)) nor `drugs._get_json`
([agent/drugs.py:52](agent/drugs.py#L52)) accepts or receives any identifier — a
downstream NCBI request cannot be attributed to a session.

There is a per-tool-call correlation id *within a turn*: LangGraph's `tool_call_id`,
used to pair a call with its result and time it
([agent/streaming.py:33](agent/streaming.py#L33) `pending: dict[str, float]`,
[56](agent/streaming.py#L56), [68-79](agent/streaming.py#L68-L79)). It is turn-scoped and
in-memory only.

No trace context, no OpenTelemetry, no request ID header, no W3C traceparent.

### Database, ORM, migrations — **none**

**There is no database.** No SQLAlchemy, no Django ORM, no psycopg, no asyncpg, no
sqlite3, no Alembic, no migrations directory, no schema file, no connection string. Greps
for `sqlalchemy|alembic|sqlite|postgres` return nothing.

State lives in exactly two places, both non-durable:
- `MemorySaver`, in-process ([server.py:47](server.py#L47)) — lost on restart.
- Browser `localStorage`, capped at 50 conversations
  ([web/app.js:71](web/app.js#L71)).

[README.md:304](README.md#L304) names the intended fix as future work: "Persist
conversations — swap `MemorySaver` for a SQLite/Postgres checkpointer." Not done.

### Audit log — **not found**

There is no audit-log table, model, dataclass, or file sink. Nothing records what was
searched, what was retrieved, what was answered, or who asked. For a system that
terminates in physician review this is the single largest gap relative to the target
architecture.

The only durable-ish artifact of a turn is the browser's `localStorage` transcript
([web/app.js:63-71](web/app.js#L63-L71)) — client-side, user-clearable, and not an audit
record by any definition.

### What is logged for LLM calls

**Nothing is persisted.** No prompts, no responses, no token counts, no cost, and no
per-call latency is stored anywhere.

What is *measured and displayed ephemerally*, per turn:
- **Tool latency** — `round(time.monotonic() - started, 2)` per tool call, emitted on the
  `tool_result` event ([agent/streaming.py:76-79](agent/streaming.py#L76-L79)).
- **Turn elapsed and tool-call count** — computed at
  [server.py:151-152](server.py#L151-L152) and emitted in the `done` event
  ([server.py:166-172](server.py#L166-L172)).
- **Raw tool output**, truncated to `MAX_TOOL_PREVIEW = 4000` chars, sent to the browser
  for the expandable cards ([server.py:43](server.py#L43),
  [server.py:163](server.py#L163)).

**No token counting and no cost tracking exist** — a grep for `token|usage|cost` in
`agent/cli_ui.py` finds only `Console.token()`, the method that prints a streamed *text*
chunk ([agent/cli_ui.py:332](agent/cli_ui.py#L332)), not a token count. LangChain's
`usage_metadata` on the response is never read.

---

## 6. Configuration and secrets

### How config is loaded — `os.getenv` at point of use

There is **no config object**. No Pydantic `BaseSettings`, no TOML, no YAML, no
`config.py`, no settings singleton. Every value is read via `os.getenv` with an inline
default at the site that needs it.

The complete configuration surface of the repository, all of it:

| Variable | Read at | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | [agent/graph.py:26](agent/graph.py#L26) (presence check only) | none — `RuntimeError` if unset |
| `OPENAI_MODEL` | [agent/graph.py:24](agent/graph.py#L24), [server.py:201](server.py#L201) | `"gpt-4o"` |
| `OPENAI_TEMPERATURE` | [agent/graph.py:25](agent/graph.py#L25) | `"0"` |
| `NCBI_TOOL_NAME` | [agent/ncbi.py:27](agent/ncbi.py#L27) | `"pubmed-faq-agent"` |
| `NCBI_EMAIL` | [agent/ncbi.py:28](agent/ncbi.py#L28) | `""` |
| `NCBI_API_KEY` | [agent/ncbi.py:29](agent/ncbi.py#L29) | `""` |
| `HOST` | [server.py:217](server.py#L217) | `"127.0.0.1"` |
| `PORT` | [server.py:218](server.py#L218) | `"8000"` |
| `NO_COLOR` | [agent/cli_ui.py](agent/cli_ui.py) (per [README.md:207](README.md#L207)) | unset |

`OPENAI_API_KEY` itself is never read into a variable — `ChatOpenAI` picks it up from the
environment internally; [agent/graph.py:26-29](agent/graph.py#L26-L29) only checks it is
present so a missing key becomes a clean startup error rather than a runtime failure.

**A load-order constraint you must respect.** `load_dotenv()` has to run *before*
`agent.ncbi` is imported, because that module captures `NCBI_API_KEY` into module-level
constants at import time ([agent/ncbi.py:27-32](agent/ncbi.py#L27-L32)) and derives
`_MIN_INTERVAL` from it. Both entry points do this explicitly with `# noqa: E402`
comments acknowledging the deliberate out-of-order imports:
[main.py:24-33](main.py#L24-L33) and [server.py:27-40](server.py#L27-L40).

The practical consequence: **the NCBI rate limit is fixed at import time and cannot be
changed at runtime.**

### Secrets — `.env` file, no secrets manager

`python-dotenv` ([requirements.txt:5](requirements.txt#L5)) reading a local `.env`. That
is the entire mechanism. No Vault, no AWS Secrets Manager, no GCP Secret Manager, no SOPS,
no sealed secrets, no keyring.

[.env.example](.env.example) is the committed template (13 lines) covering
`OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_TEMPERATURE`, `NCBI_API_KEY`, `NCBI_EMAIL`,
`NCBI_TOOL_NAME`.

`.gitignore` handles it correctly ([.gitignore:1-6](.gitignore#L1-L6)):

```
.env
.env.*
!.env.example
```

**A real `.env` file exists on disk** (637 bytes, not staged, correctly ignored). I did
not read its contents.

`langgraph.json` also points Studio at the same file: `"env": ".env"`
([langgraph.json:6](langgraph.json#L6)).

### Environment differentiation — **none**

There is **no dev/staging/prod distinction anywhere.** No `ENV`, `APP_ENV`, `STAGE`, or
`DEBUG` variable; no per-environment config files; no conditional behavior on environment.
`HOST` defaults to `127.0.0.1` ([server.py:217](server.py#L217)) — loopback only — and
uvicorn is invoked in-process via `uvicorn.run(...)`
([server.py:220](server.py#L220)) rather than through a process manager. There is no
Dockerfile, no compose file, no deployment manifest of any kind. This is a
development-only setup.

---

## 7. Testing

### Framework and layout

**There is no test framework in use.** No pytest is installed in `.venv`, no
`pyproject.toml`, no `setup.cfg`, no `tox.ini`, no `conftest.py`, no `pytest.ini`.

Tests are **plain Python scripts with a `__main__` block that calls each test function in
sequence** and raises on failure. Five files in [tests/](tests/):

| File | Lines | Kind | What it covers |
| --- | --- | --- | --- |
| [tests/test_tiers.py](tests/test_tiers.py) | 337 | offline | tool registry, registry access terms, guideline bodies, prompt/tool coupling, calculator reference values, result-block round-trip |
| [tests/test_parsing.py](tests/test_parsing.py) | 153 | offline | E-utilities XML/JSON parsing |
| [tests/test_render.py](tests/test_render.py) | 195 | offline | streaming CLI markdown renderer |
| [tests/test_web.py](tests/test_web.py) | 203 | offline | SSE contract and stream translation |
| [tests/test_markdown.mjs](tests/test_markdown.mjs) | 139 | offline, **Node** | browser markdown renderer |
| [tests/live_check.py](tests/live_check.py) | 107 | **live** | every tool against real APIs |

Each file bootstraps its own import path rather than relying on installed-package
semantics — e.g. [tests/test_tiers.py:18](tests/test_tiers.py#L18):

```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

Assertion style is inconsistent between files: `test_tiers.py` defines its own
`check(condition, message)` helper ([tests/test_tiers.py:32-34](tests/test_tiers.py#L32-L34)),
while `test_parsing.py` and `test_web.py` use bare `assert`. `test_parsing.py`'s docstring
claims it can run "with `python -m pytest tests/`"
([tests/test_parsing.py:6](tests/test_parsing.py#L6)) — that would work by pytest's
name-based collection, but pytest is not a declared or installed dependency.

### How external HTTP is handled in tests — monkeypatching, no VCR

**No VCR, no cassettes, no `responses`, no `requests-mock`.** Two distinct patterns:

**Pattern A — monkeypatch the module-private HTTP helper** (used for the NCBI layer). This
is the fixture pattern of the codebase.
[tests/test_parsing.py:18-34](tests/test_parsing.py#L18-L34):

```python
class FakeResp:
    def __init__(self, *, json_data=None, text_data=""):
        self._json = json_data
        self.text = text_data

    def json(self):
        return self._json


def patch_get(mapping):
    """Patch ncbi._get to dispatch on endpoint name."""
    def fake_get(endpoint, params, timeout=30):
        for key, resp in mapping.items():
            if key in endpoint:
                return resp
        raise AssertionError(f"unexpected endpoint {endpoint}")
    ncbi._get = fake_get  # type: ignore[assignment]
```

Used as `patch_get({"efetch": FakeResp(text_data=PUBMED_XML)})`
([tests/test_parsing.py:97](tests/test_parsing.py#L97)) with realistic payload fixtures
inlined as module constants ([tests/test_parsing.py:37-93](tests/test_parsing.py#L37-L93)).

Two things to note: the patch is **global and never restored** — there is no teardown, so
test order matters within a file. And it patches a **name-private helper** (`_get`), which
means a new client module must expose an equivalent single choke point or it will not be
testable this way. Notably, `drugs._get_json` has **no equivalent test** — the Tier 4
client has no offline coverage at all.

**Pattern B — a fake agent object** (used for the graph/stream layer).
[tests/test_web.py:42-88](tests/test_web.py#L42-L88) defines `FakeAgent` with `get_state`
and a `stream()` generator that yields the exact `("updates", ...)` / `("messages", ...)`
tuples LangGraph produces, plus a `NonStreamingAgent` subclass for the no-token-chunks
path. It is injected by direct module-global assignment
([tests/test_web.py:94-95](tests/test_web.py#L94-L95)):

```python
server._agent = fake
server._startup_error = None
```

and driven through `asyncio.get_event_loop().run_until_complete(run())`
([tests/test_web.py:105](tests/test_web.py#L105)). Its docstring at
[tests/test_web.py:51-53](tests/test_web.py#L51-L53) makes the sync/async boundary
explicit: "It is deliberately synchronous: the real tools block on HTTP, so the server
runs the stream on a worker thread."

**Live tests hit real APIs with no recording.** [tests/live_check.py](tests/live_check.py)
invokes each tool once with a representative payload
([tests/live_check.py:27-50](tests/live_check.py#L27-L50)) and asserts the output parses
back into citable records. It treats API downtime as a reportable failure rather than an
error ([tests/live_check.py:70-73](tests/live_check.py#L70-L73)) and needs no OpenAI key.

### CI — **none**

**There is no CI.** No `.github/` directory, no `.gitlab-ci.yml`, no CircleCI, no Jenkins,
no pre-commit hooks. Tests are run by hand, one command per file, as documented at
[README.md:232-240](README.md#L232-L240):

```bash
python tests/test_tiers.py
python tests/test_parsing.py
python tests/test_render.py
python tests/test_web.py
node   tests/test_markdown.mjs
python tests/live_check.py     # live
```

There is no runner that executes all of them, and no exit-code aggregation.

---

## 8. Conventions

### Type hints — thorough, but unchecked

Type hints are **consistently applied** across the codebase: function parameters, return
types, dataclass fields, and module-level collections. Examples:
[agent/ncbi.py:104](agent/ncbi.py#L104), [agent/drugs.py:223-225](agent/drugs.py#L223-L225),
[agent/tools/formatting.py:60](agent/tools/formatting.py#L60),
[agent/streaming.py:31](agent/streaming.py#L31). This matters more than usual here because
**LangChain derives tool schemas from the signatures** — the hints are load-bearing, not
documentation.

**No type checker is configured or enforced.** No mypy, no pyright, no
`pyproject.toml`/`setup.cfg`/`mypy.ini`, no CI to run one. The single `# type: ignore` in
the repository is at [tests/test_parsing.py:34](tests/test_parsing.py#L34).

Every module opens with `from __future__ import annotations` — [agent/ncbi.py:10](agent/ncbi.py#L10),
[agent/drugs.py:19](agent/drugs.py#L19), [agent/graph.py:10](agent/graph.py#L10),
[agent/registry.py:15](agent/registry.py#L15), [server.py:17](server.py#L17),
[main.py:19](main.py#L19), and all tool modules. This is **required, not stylistic**: the
venv runs **Python 3.9.6**, where `list[str]`, `dict[str, int]`, and `X | None` are not
valid at runtime without it. Code using those forms — e.g.
`checkpointer: MemorySaver | None` at [agent/graph.py:33](agent/graph.py#L33),
`_startup_error: str | None` at [server.py:49](server.py#L49) — depends on it. The README
claims "Requires Python 3.9+" ([README.md:126](README.md#L126)).

### Error handling — flat, per-module, no hierarchy

There is **no shared exception hierarchy.** Three unrelated custom exceptions, each
inheriting directly from a builtin, with no common base:

```python
class NCBIError(RuntimeError):          # agent/ncbi.py:37-38
    """Raised when an E-utilities request fails."""

class DrugDataError(RuntimeError):      # agent/drugs.py:39-40
    """Raised when a drug-data request fails."""

class CalculatorError(ValueError):      # agent/calculators.py:21-22
    """Raised when inputs are missing, unparseable, or out of range."""
```

The consistent **convention** — and it is genuinely consistent — is that **a tool never
raises into the graph.** Every tool catches its module's exception at the boundary and
returns an explanatory string the model can act on:

- [agent/tools/tier1_literature.py:30-33](agent/tools/tier1_literature.py#L30-L33) —
  `except ncbi.NCBIError as exc: return f"StatPearls search failed: {exc}"`
- [agent/tools/tier4_drugs.py:41-42](agent/tools/tier4_drugs.py#L41-L42)
- [agent/tools/tier2_reference.py:73-79](agent/tools/tier2_reference.py#L73-L79) — the
  calculator goes further and returns *recovery instructions* to the model.

Failure text is then classified for the UI by `summarize_tool_result`
([agent/cli_ui.py:222-240](agent/cli_ui.py#L222-L240)), which sniffs the first line for
`failed`, `error`, `cannot`, `unknown`, or a leading `no ` to decide whether the card
renders green or yellow. **This is string-sniffing, not typed error propagation** — a new
tool's failure messages must match those prefixes to render correctly.

Three deliberate broad catches, each with a `# noqa: BLE001` and a justifying comment:
[agent/ncbi.py:336-337](agent/ncbi.py#L336-L337) (malformed markup must not break a turn),
[server.py:124-125](server.py#L124-L125) (surfaced to the client as an error event),
[main.py:114-115](main.py#L114-L115) (keep the REPL alive). Network failures in
`fetch_bookshelf_page` degrade silently to an empty cached result
([agent/ncbi.py:322-324](agent/ncbi.py#L322-L324)).

### Async — sync core, thin async shell, one explicit bridge

The codebase is **synchronous throughout `agent/`** and **async only in `server.py`**.
There is exactly one boundary, and it is documented and deliberate.

**The bridge** — [server.py:110-136](server.py#L110-L136):

```python
async def _agent_events(agent, payload: dict, config: dict) -> AsyncIterator[Any]:
    """Yield the agent's UI events from an async context.

    The tools do blocking HTTP against the source APIs, so the sync stream is
    run on a worker thread and bridged into the event loop through a queue —
    one proven execution path for both front ends.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce() -> None:
        try:
            for event in stream_events(agent, payload, config):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:  # noqa: BLE001 - surfaced to the client below
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)

    threading.Thread(target=produce, name="agent-turn", daemon=True).start()
    ...
```

So: FastAPI handler (async) → `stream_turn` (async generator) → `_agent_events` (async) →
**a daemon `threading.Thread`** → `stream_events` (sync generator,
[agent/streaming.py:31](agent/streaming.py#L31), explicitly "Synchronous, like the tools it
wraps") → `agent.stream(...)` (sync) → tool functions (sync) → `requests` (blocking).

Events cross back via `loop.call_soon_threadsafe` onto an `asyncio.Queue`.

**Three consequences a new component must respect:**

1. **Tool functions must be sync.** They execute on a worker thread; an `async def` tool
   would need its own event loop or LangChain's async tool path, which nothing here uses.
2. **The rate limiters are `threading.Lock` + `time.sleep`**
   ([agent/ncbi.py:41-47](agent/ncbi.py#L41-L47)). `time.sleep` on the event loop would
   block every concurrent request; it is only safe because it runs on the worker thread.
   An async client cannot reuse these limiters as-is.
3. **One worker thread per turn**, spawned per request
   ([server.py:129](server.py#L129)). Concurrency is bounded by threads, not by an event
   loop, and the two module-global throttles are shared across all of them.

### Formatter / linter

**Nothing is configured.** No Black, no Ruff, no flake8, no isort, no pre-commit — no
config file for any of them exists (verified: no `pyproject.toml`, `setup.cfg`, `tox.ini`,
`.flake8`, `.pre-commit-config.yaml`).

Style is nonetheless **highly consistent by hand**, and worth matching:
- ~88-character line width.
- A repeated section-divider comment, exactly 79 hyphens:
  `# ------...------ #` — e.g. [agent/ncbi.py:72-74](agent/ncbi.py#L72-L74),
  [agent/drugs.py:81-83](agent/drugs.py#L81-L83),
  [agent/registry.py:37-39](agent/registry.py#L37-L39).
- Double-quoted strings throughout.
- A substantial module docstring on every file explaining *why* the module exists, not
  just what it does — see [agent/tools/formatting.py:1-18](agent/tools/formatting.py#L1-L18)
  or [agent/registry.py:1-14](agent/registry.py#L1-L14) as exemplars.
- `# noqa: E402` on deliberately late imports ([main.py:28-33](main.py#L28-L33)),
  `# noqa: BLE001` on deliberate broad catches, `# pragma: no cover - network` on
  unreachable network branches ([agent/ncbi.py:67](agent/ncbi.py#L67),
  [agent/drugs.py:63](agent/drugs.py#L63)).

The `# noqa` codes are flake8/ruff codes, which suggests a linter was used at some point
even though no config survives.

---

## Integration constraints

Non-negotiable facts a new search client must respect.

1. **Everything under `agent/` is synchronous and blocking.** All outbound HTTP is
   `requests`. If the new client is async, it must be bridged the way
   [server.py:110-136](server.py#L110-L136) bridges the agent stream — a worker thread
   plus `loop.call_soon_threadsafe` onto an `asyncio.Queue`. There is no async HTTP client
   in use to build on (`httpx` is present but only as a transitive dependency).

2. **Tool functions must be sync and must return a plain `str`.** Every one of the 13
   tools in `ALL_TOOLS` does. `create_react_agent` is driven through the sync
   `agent.stream(...)` path at [agent/streaming.py:37-39](agent/streaming.py#L37-L39). No
   async tool path exists anywhere in this codebase.

3. **Python 3.9.6.** `from __future__ import annotations` is mandatory in every new module
   that uses `list[str]`, `dict[str, X]`, or `X | None`. No `match` statements, no
   `ExceptionGroup`, no PEP 604 unions at runtime.

4. **Pydantic v2** (`2.13.4`) — but it is used *only* for FastAPI request bodies at
   [server.py:66-76](server.py#L66-L76). Every domain type in the codebase is a stdlib
   `dataclass`, several `frozen=True`. Introducing Pydantic models for domain objects
   would be a new convention, not an existing one.

5. **No distributed rate limiter exists.** Both limiters are per-process
   `threading.Lock` + `time.sleep` globals ([agent/ncbi.py:31-47](agent/ncbi.py#L31-L47),
   [agent/drugs.py:33-49](agent/drugs.py#L33-L49)). Any multi-process or multi-container
   deployment will multiply the effective request rate and can breach NCBI's 3/s (or 10/s)
   limit. No Redis exists to build a shared limiter on.

6. **The NCBI rate limit is fixed at import time.** `_MIN_INTERVAL`
   ([agent/ncbi.py:32](agent/ncbi.py#L32)) is derived from `NCBI_API_KEY` when the module
   loads, so `load_dotenv()` must run before `agent.ncbi` is imported — both entry points
   do this deliberately with `# noqa: E402` ([main.py:24-33](main.py#L24-L33),
   [server.py:27-40](server.py#L27-L40)). The limit cannot be changed at runtime.

7. **No retry, no backoff, no circuit breaker.** One failed HTTP call becomes one failed
   tool call, returned to the model as an error *string*. Timeout is a hardcoded
   `timeout: int = 30` in each helper with no env override and no connect/read split.

8. **The tool result wire format is a hard contract.** Output must be built by
   `format_records` / `format_articles`
   ([agent/tools/formatting.py:60-74](agent/tools/formatting.py#L60-L74)) so that
   `parse_result_blocks` ([77-108](agent/tools/formatting.py#L77-L108)) can recover
   `{title, meta, url, snippet}`. The web UI reconstructs its source cards and citation
   chips exclusively from parsing the tool's own text. A tool with a bespoke layout loses
   its citations silently — no error, just missing chips. Round-tripping is asserted at
   [tests/test_tiers.py:228-262](tests/test_tiers.py#L228-L262).

9. **Every tool must be clipped to `MAX_RECORD_CHARS = 4000` per record**
   ([agent/tools/formatting.py:34](agent/tools/formatting.py#L34)). The comment at lines
   30-34 records why: unclipped full text exceeded the model's per-minute token limit and
   the request *failed outright rather than degrading*. Going through the shared formatters
   gets this for free.

10. **Tool docstrings must start `TIER N —`**, and every tool name must appear in
    `SYSTEM_PROMPT`. Both are enforced by tests
    ([tests/test_tiers.py:52-58](tests/test_tiers.py#L52-L58),
    [tests/test_tiers.py:98-108](tests/test_tiers.py#L98-L108)). The prompt is a hand-written
    f-string ([agent/prompts.py:24-146](agent/prompts.py#L24-L146)) — adding a tool without
    editing it breaks the suite.

11. **A licensed source must not claim a tool.** `test_registry_access_terms`
    ([tests/test_tiers.py:69-70](tests/test_tiers.py#L69-L70)) asserts
    `access == LICENSED` implies `tool == ""`. **DynaMed is currently registered as
    `LICENSED` at [agent/registry.py:141-149](agent/registry.py#L141-L149)** — wiring a
    DynaMed client requires flipping its `access` to `INGESTIBLE` in the same change, or
    the test fails. The prompt's "never quote these" list regenerates from that field
    ([agent/prompts.py:19-21](agent/prompts.py#L19-L21),
    [agent/prompts.py:117](agent/prompts.py#L117)).

12. **No tool may be named anything containing "interaction."**
    [tests/test_tiers.py:311-319](tests/test_tiers.py#L311-L319) asserts this outright, as
    a deliberate safety constraint: production-grade interaction checking needs a Lexicomp
    or Micromedex license and must not ship on LLM output.

13. **There is no persistence of any kind.** `MemorySaver`
    ([server.py:47](server.py#L47)) is in-process and dies on restart; the only other store
    is browser `localStorage` ([web/app.js:63-71](web/app.js#L63-L71)). No database, no
    ORM, no migrations. Anything the expertise layer needs to durably record — retrieved
    evidence, provenance, physician-review state — has no home today.

14. **There is no logging.** Zero `import logging` in the repository. Any observability the
    new client emits will be the first in the codebase, and there is no existing logger,
    format, or convention to conform to.

15. **`thread_id` does not reach the HTTP layer.** Neither `ncbi._get`
    ([agent/ncbi.py:59](agent/ncbi.py#L59)) nor `drugs._get_json`
    ([agent/drugs.py:52](agent/drugs.py#L52)) accepts a correlation identifier. Attributing
    an outbound request to a session requires threading a new parameter through, or a
    context-local.

16. **No LangSmith, no tracing, no token or cost accounting.** Zero hits for
    `LANGCHAIN_*` / `LANGSMITH*` across all config and source files.

17. **New client modules must expose a single patchable HTTP choke point** to be testable
    the way this codebase tests — `patch_get` at
    [tests/test_parsing.py:27-34](tests/test_parsing.py#L27-L34) monkeypatches `ncbi._get`
    by name. There is no VCR, no cassettes, no `responses` library, and no pytest.

18. **`agent/streaming.py` is the only translator** from LangGraph events to the UI
    vocabulary ([agent/streaming.py:31-93](agent/streaming.py#L31-L93)). Any new event a
    new layer emits is invisible to both front ends unless mapped there.

19. **Error text is classified by string prefix, not by type.**
    `summarize_tool_result` ([agent/cli_ui.py:222-240](agent/cli_ui.py#L222-L240)) sniffs
    for `failed`, `error`, `cannot`, `unknown`, or a leading `no `. New failure messages
    must match to render as a warning rather than a false success.

20. **The repository has no commits and no CI.** Nothing is versioned; nothing is
    automatically verified.

---

## Reusable vs. build-new

| Reuse — and where it lives | Build new |
| --- | --- |
| **E-utilities client** — `esearch`/`esummary`/`efetch` plus PubMed XML, JATS, and Bookshelf parsing: [agent/ncbi.py:104-236](agent/ncbi.py#L104-L236), [301-429](agent/ncbi.py#L301-L429). Directly reusable for PubMed/PMC retrieval. | **Europe PMC client.** Nothing exists — no code, no registry entry, no URL constant. |
| **High-level search helpers** with MEDLINE scoping fragments: [agent/ncbi.py:435-518](agent/ncbi.py#L435-L518), `COCHRANE_TA`/`LANDMARK_TA`/`GUIDELINE_PT` at [456-468](agent/ncbi.py#L456-L468). | **DynaMed (or any licensed point-of-care) client.** Registered as `LICENSED`, deliberately unwired: [agent/registry.py:141-149](agent/registry.py#L141-L149). No auth flow, no client, no token handling exists for any authenticated API — all four current APIs are keyless. |
| **The source registry as data** — access terms (`INGESTIBLE`/`CITE_ONLY`/`LICENSED`), canonical URLs, per-body PubMed fragments: [agent/registry.py:20-35](agent/registry.py#L20-L35), [169-345](agent/registry.py#L169-L345). Extend it rather than inventing a parallel catalog. | **Local PMC / guideline corpus.** No vector store, no embeddings, no chunker, no chunk schema, no index. Zero hits for `chroma|pgvector|pinecone|weaviate|qdrant|embedding|vector`. Entirely greenfield, including the chunk metadata model. |
| **The result wire format and its parser** — `Record`, `format_records`, `format_articles`, `parse_result_blocks`, `_clip`: [agent/tools/formatting.py:26-108](agent/tools/formatting.py#L26-L108). Mandatory, not optional (constraint 8). | **Retry / backoff / circuit breaker.** None exists. `tenacity` is installed transitively but unused. |
| **The `clamp` coercion helper** for LLM-supplied numbers: [agent/tools/formatting.py:111-116](agent/tools/formatting.py#L111-L116). | **Distributed rate limiting.** Current limiters are per-process globals ([agent/ncbi.py:31-47](agent/ncbi.py#L31-L47), [agent/drugs.py:33-49](agent/drugs.py#L33-L49)). No Redis, no shared bucket. |
| **The tool registration pattern** — `@tool` + `TOOLS`/`LABELS` + auto-assembly: [agent/tools/__init__.py:31-52](agent/tools/__init__.py#L31-L52). Well-factored; a new tier module drops in. | **A general caching layer.** The only cache is one unbounded, TTL-less, non-thread-safe dict for Bookshelf pages: [agent/ncbi.py:289](agent/ncbi.py#L289), [310-350](agent/ncbi.py#L310-L350). No TTL convention exists to follow. |
| **The sync→async bridge pattern** — worker thread + `call_soon_threadsafe` + `asyncio.Queue`: [server.py:110-136](server.py#L110-L136). Copy this shape if the new client is async. | **A shared HTTP client.** The two existing helpers ([agent/ncbi.py:59-69](agent/ncbi.py#L59-L69), [agent/drugs.py:52-64](agent/drugs.py#L52-L64)) are duplicated, not shared. Unifying them is itself a refactor. |
| **The stream→UI event translator**: [agent/streaming.py:31-93](agent/streaming.py#L31-L93). Extend for new event types. | **Structured LLM output validation.** No `with_structured_output`, no JSON mode, no output parser. Citation discipline is prompt-only ([README.md:120](README.md#L120)). |
| **The input-spec + coercion model** for untrusted LLM values — `Input`, `_num`, `_bool`, `_choice`, `coerce`: [agent/calculators.py:25-128](agent/calculators.py#L25-L128). Note especially the missing-bool-raises rule at [85-92](agent/calculators.py#L85-L92). | **Logging and observability, entirely.** No logging library, no correlation ID at the HTTP layer, no token counts, no cost, no LangSmith. |
| **The offline test fixtures** — `patch_get`/`FakeResp` ([tests/test_parsing.py:18-34](tests/test_parsing.py#L18-L34)) and `FakeAgent` ([tests/test_web.py:42-88](tests/test_web.py#L42-L88)). | **Persistence and audit.** No database, no ORM, no migrations, no audit table. Required before physician review means anything. |
| **The live smoke-check harness** — one representative call per tool, asserting citable output: [tests/live_check.py:27-104](tests/live_check.py#L27-L104). Extend `CHECKS` with new tools. | **Layered orchestrator, session state object, layer handoff, physician-review gate.** None of it exists. The graph is a four-line `create_react_agent` ([agent/graph.py:40-43](agent/graph.py#L40-L43)). |
| **`.env` + `python-dotenv` config loading** (respecting the import-order constraint): [main.py:24-33](main.py#L24-L33), [server.py:27-40](server.py#L27-L40). | **A config object, secrets manager, and environment separation.** Config is scattered `os.getenv` calls; secrets are a `.env` file; there is no dev/staging/prod distinction at all. |
| — | **Provider abstraction.** `ChatOpenAI` is constructed directly at [agent/graph.py:22-30](agent/graph.py#L22-L30). No Anthropic/Gemini path. |
| — | **CI, linting, and type checking.** No `.github/`, no `pyproject.toml`, no mypy/pyright/ruff config, no pytest. |

---

## Open questions

These could not be determined from the code and need a human answer.

1. **Is this repository the intended home for the expertise layer, or a reference
   prototype?** No Curie orchestrator code is present here — no intake, routing,
   assessment, plan, formulary, or safety layer; no session state; no physician review.
   Either the orchestrator lives in a different repository, or it does not exist yet. Which
   it is changes almost every design decision, and I cannot tell from this codebase.

2. **The README claims lexical reranking that I could not find in the code.**
   [README.md:313](README.md#L313) states "Reranking is lexical (BM25 + title precision)."
   There is no BM25 implementation, no title-precision scorer, and no reranking step
   anywhere — results are returned in NCBI's `sort=relevance` order
   ([agent/ncbi.py:104-114](agent/ncbi.py#L104-L114)). The only ranking function in the
   repository is the label-quality tuple sort at
   [agent/drugs.py:260-278](agent/drugs.py#L260-L278), which is not BM25 and is not
   reranking. Was reranking removed, never merged, or is the README aspirational?

3. **`Article.pub_types` is populated but never consumed.** The comment at
   [agent/ncbi.py:85-88](agent/ncbi.py#L85-L88) says "The evidence layer prices a review
   above a trial, so this has to be read from the record rather than guessed" — but no
   evidence-grading code exists, and no caller reads the field. Is there a planned
   evidence-grading component this was staged for? That may be exactly what the expertise
   layer is meant to become.

4. **What is the deployment target?** No Dockerfile, no compose file, no process manager,
   no deployment manifest; `HOST` defaults to loopback ([server.py:217](server.py#L217))
   and uvicorn runs in-process ([server.py:220](server.py#L220)). Whether this ever runs
   multi-process determines whether the per-process rate limiters (constraint 5) are an
   immediate blocker or a future one.

5. **Is a lockfile intended?** `requirements.txt` uses `>=` ranges only, and installed
   versions have drifted well past the floors (`langgraph>=0.2.60` → `0.6.11` installed;
   `langchain-openai>=0.2.14` → `0.3.35`). Should the new work pin, and to what?

6. **Is Python 3.9 a hard floor?** The venv is 3.9.6 and the README says "3.9+"
   ([README.md:126](README.md#L126)). Several conveniences a new client would want are
   unavailable. Can we target 3.11+?

7. **Do we have, or expect, a DynaMed license — and on what terms?** The registry records
   "License required. Not wired up" ([agent/registry.py:147](agent/registry.py#L147)).
   Whether the API is REST/JSON, what auth it uses, whether content may be ingested or only
   cited, and what the rate limits are all determine the client's shape. None of it is
   documented here, and all four currently-wired APIs are keyless, so there is no
   authenticated-client pattern to copy.

8. **What is the local PMC/guideline corpus, concretely?** Source, size, update cadence,
   and licensing are all unspecified. There is no ingestion code, no storage, and no chunk
   schema to extend — this is a design decision, not a discovery.

9. **What must the audit trail capture, and under what retention/compliance regime?** A
   pipeline terminating in physician review implies durable provenance for every retrieved
   claim, but there is no database, no audit model, and no PHI-handling code anywhere. Is
   this HIPAA-scoped? That determines storage, logging, and retention design before any
   code is written.

10. **Is `thread_id` the intended session identifier for the wider pipeline, or will Curie
    supply its own?** It is currently a bare `uuid4().hex` with no user, patient, or
    encounter association ([main.py:84](main.py#L84), [server.py:73](server.py#L73)).

11. **Should the expertise layer reuse the four-tier source model, or is that specific to
    this FAQ agent?** The tier abstraction is deeply baked in — it drives tool docstrings,
    the prompt routing table, UI grouping, and two tests. Whether it survives into Curie is
    an architectural call I cannot make from the code.

12. **The `README.md` ends with an unfinished `TODO : \ - rate limit \`**
    ([README.md:321-323](README.md#L321-L323)). Is the current throttle known-inadequate
    for a specific reason the author had in mind? That context would be useful.

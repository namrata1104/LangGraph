# Lufthansa Strategic Intelligence Agent

An AI-powered Strategic Intelligence Agent built for Lufthansa Group. The system automatically collects live information about the company from the public web, stores and organizes it for semantic search, and uses an explicit LangGraph state graph to reason like a CEO advisor — producing validated, evidence-based strategic recommendations through an interactive executive dashboard.

The goal of this project is not information retrieval or summarization. The goal is **strategic decision-making**: the system is designed to answer the question *"If you were the CEO today, what would you do next and why?"*

---

## Table of Contents

- [Introduction](#introduction)
- [System Architecture Diagram](#system-architecture-diagram)
- [Data Flow Diagram](#data-flow-diagram)
- [Technology Stack](#technology-stack)
- [AI Agent Layer](#ai-agent-layer)
- [Design Decisions](#design-decisions)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)

---

## Introduction

Organizations today are surrounded by a continuous flow of information — news, financial reports, competitor activity, customer feedback, and industry trends. The challenge is no longer *finding* information; it is *transforming* it into strategic decisions.

This project builds an AI Strategic Intelligence Agent for Lufthansa Group that:

1. **Collects** live, real information about Lufthansa from multiple independent public sources, in both English and German
2. **Cleans and filters** the data to keep only relevant, deduplicated content
3. **Stores** that information in a searchable knowledge repository
4. **Demonstrates explicit AI agent behaviour** — planning before execution, tool usage beyond the LLM, retrieval and use of evidence, analysis of risks/opportunities/trends, autonomous decision-making, and validation of recommendations
5. **Produces** evidence-based recommendations with expected impact and risk assessment, all through a validated, multi-step state graph
6. **Analyzes sentiment** across news and public/community sources
7. **Presents** everything through an interactive Streamlit dashboard, including a live query feature

---

## System Architecture Diagram

```mermaid
flowchart TB
    subgraph Collection["Data Collection Layer"]
        direction LR
        A1[DuckDuckGo]
        A2[Wikipedia<br/>EN + DE]
        A3[Google News<br/>RSS]
        A4[Reddit RSS]
    end

    Processing["Processing Layer<br/>clean · deduplicate · filter · embed"]

    C1[(ChromaDB<br/>Knowledge Repository)]

    subgraph AgentLayer["AI Agent Layer (agent_graph.ipynb) — LangGraph state graph"]
        direction TB
        G1[Plan → Retrieve → Analyze<br/>risks / opportunities / trends<br/>in parallel]
        G2[Plan → Brief → Recommend]
        GV{Validate}
        G1 --> G2 --> GV
        GV -->|"issue found,<br/>retries left"| G2
        GV -->|"evidence-shaped issue,<br/>retrieval budget left"| G1

        subgraph Tools["Shared Tools"]
            direction LR
            T1[tool_search<br/>ChromaDB query]
            T2[tool_llm<br/>backend-agnostic LLM call]
            T3[tool_validate<br/>rule-based check]
        end

        G1 -.calls.-> T1
        G1 -.calls.-> T2
        G2 -.calls.-> T2
        GV -.calls.-> T3
    end

    Sentiment[Sentiment Analysis<br/>sentiment_analysis.ipynb]

    Presentation["Presentation Layer<br/>Streamlit Dashboard · Live Strategic Query"]

    A1 & A2 & A3 & A4 --> Processing --> C1
    C1 --> G1
    C1 --> Sentiment
    GV --> Presentation
    Sentiment --> Presentation
```

**Reasoning engine:** All LLM-based reasoning (AI Agent Layer, Live Strategic Query) goes through `tool_llm`, a single backend-agnostic function that reads `LLM_BACKEND` from `.env` and speaks either Ollama's local API or any OpenAI-compatible chat-completions endpoint. Currently configured: **`openai/gpt-oss-20b` via Groq's free tier** — an open-weight model (Apache 2.0, released by OpenAI), served over a hosted API rather than run locally, which still satisfies the project requirement that the reasoning engine must not be a paid commercial LLM API (that requirement is about the *model* not being proprietary — GPT-4/Claude/Gemini-class — not about where it's physically executed). See [Design Decisions](#design-decisions) for the full reasoning behind this specific model, including the three alternatives that were tried and measured first.

---

## Data Flow Diagram

```mermaid
flowchart TB
    Web([Public Web<br/>DuckDuckGo · Wikipedia · Google News · Reddit])
    Raw[Raw Documents<br/>JSON]
    Prep[Preprocessing<br/>clean · dedupe · filter · embed]
    Chroma[(ChromaDB<br/>Knowledge Repository)]

    Web -->|live search queries| Raw
    Raw --> Prep
    Prep -->|384-dim vectors + metadata| Chroma

    subgraph Agent["AI Agent Layer Path (LangGraph nodes)"]
        direction TB
        P[plan_market]
        R[retrieve]
        AN["analyze_risks / _opportunities / _trends<br/>(parallel branches)"]
        J{join_analysis:<br/>any results?}
        PR[plan_recommend]
        BR[brief]
        RE[recommend]
        VA{validate}
        FIN[finalize:<br/>agent_log.json<br/>+ validated output]

        P --> R --> AN --> J
        J -->|no| FIN
        J -->|yes| PR --> BR --> RE --> VA
        VA -->|"evidence-shaped issue,<br/>retrieval budget left"| R
        VA -->|"other issue,<br/>attempts left"| RE
        VA -->|"passed, or budget exhausted"| FIN
    end

    Sent[Sentiment Analysis<br/>News / Public + Trends]
    Live[Live Strategic Query]
    Dashboard[Streamlit Dashboard]

    Chroma -->|tool_search| R
    Chroma -->|sentiment model| Sent
    Chroma -->|live query| Live

    FIN --> Dashboard
    Sent --> Dashboard
    Live --> Dashboard
```

---

## Technology Stack

| Layer | Component | Choice | Reason |
|---|---|---|---|
| Collection | Web search | DuckDuckGo (`ddgs`) | Free, no API key, doesn't block automated requests (unlike Google or direct site scraping) |
| Collection | Encyclopedic data | `wikipediaapi` (English + German) | Structured background on Lufthansa Group and its subsidiaries |
| Collection | News | Google News RSS (targeted queries) | Free, live, Lufthansa-specific results |
| Collection | Community | Reddit RSS (`r/lufthansa`) | Genuine community discussion, verified relevant |
| Storage | Knowledge repository | ChromaDB | Stores text, embeddings, and metadata together; built-in persistence and similarity search |
| Storage | Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual (English + German), lightweight, 384-dimension vectors |
| Storage | Similarity metric | Cosine similarity | Measures meaning (vector direction), unaffected by document length |
| Agent Layer | Reasoning LLM | `openai/gpt-oss-20b` via Groq (free tier, OpenAI-compatible) | Open-weight (Apache 2.0), satisfies "no paid commercial API" requirement; the only one of four real backends tested (Groq/Qwen, NVIDIA/Mistral, NVIDIA/Llama, Groq/gpt-oss) that was reliable in practice, not just on paper — see Design Decisions |
| Agent Layer | Orchestration | LangGraph (`StateGraph`, nodes, conditional edges) | Explicit state graph: control flow stays a plain Python function reading state at every edge (the LLM never picks the next node) while gaining checkpointing, cycles, and safe parallel fan-out for free |
| Agent Layer | Tools | `tool_search`, `tool_llm`, `tool_validate` | Explicit, named capabilities the graph's nodes call — satisfies "tool usage beyond the LLM itself" rather than one black-box LLM call |
| Agent Layer | Validation | Rule-based Python checks (not LLM) | Deterministic pass/fail on evidence count and rating values, independent of model randomness |
| Sentiment | Classification model | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Multilingual, 3-class (positive/negative/neutral), empirically tested as most accurate on business/news text |
| Presentation | Dashboard | Streamlit | Fast to build, interactive widgets, suitable for live demo |
| Presentation | Visualization | Matplotlib + Plotly | Static charts for simple comparisons, interactive charts for trend exploration |

---

## AI Agent Layer

### Why this exists

A single prompt-to-response call — User -> Prompt -> LLM + RAG -> Response — uses an LLM successfully but does not demonstrate explicit AI agent behaviour. The agent layer was built to satisfy the six required agentic capabilities:

- Planning before execution
- Tool usage beyond the LLM itself
- Retrieval and use of evidence
- Analysis of risks, opportunities, and trends
- Autonomous decision-making
- Validation of recommendations before presenting them

### Architecture

`notebooks/agent_graph.ipynb` implements the same six agentic capabilities as an explicit **LangGraph state graph** — eleven nodes and two deterministic routers, compiled with a SQLite checkpointer so a crash or kernel restart resumes from the failed node instead of re-running every LLM call. The diagram below is generated directly from the compiled graph (`graph.get_graph().draw_mermaid()`), so it cannot drift from the actual code:

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	plan_market(plan_market)
	retrieve(retrieve)
	analyze_risks(analyze_risks)
	analyze_opportunities(analyze_opportunities)
	analyze_trends(analyze_trends)
	join_analysis(join_analysis)
	plan_recommend(plan_recommend)
	brief(brief)
	recommend(recommend)
	validate(validate)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> plan_market;
	analyze_opportunities --> join_analysis;
	analyze_risks --> join_analysis;
	analyze_trends --> join_analysis;
	brief --> recommend;
	join_analysis -.-> finalize;
	join_analysis -.-> plan_recommend;
	plan_market --> retrieve;
	plan_recommend --> brief;
	recommend --> validate;
	retrieve --> analyze_opportunities;
	retrieve --> analyze_risks;
	retrieve --> analyze_trends;
	validate -.-> finalize;
	validate -.-> recommend;
	validate -.-> retrieve;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

**`plan_market`** asks the LLM for one search query per category (risks, opportunities, trends) — content only, validated against a strict shape with a hardcoded fallback if the model returns anything unusable. **`retrieve`** calls `tool_search` for each category. **`analyze_risks`/`analyze_opportunities`/`analyze_trends`** fan out in parallel, each calling `tool_llm` to extract structured findings from its slice of retrieved evidence. **`join_analysis`** is a pure sync node with no LLM call — every parallel branch must land here before the graph decides what to do next, which is what makes the "abort if nothing was found" check actually work (a conditional edge hung off just one of three parallel branches wouldn't gate the other two). **`plan_recommend` → `brief` → `recommend`** synthesize the executive briefing and draft exactly three recommendations, then **`validate`** — a rule-based, non-LLM check — verifies them before `finalize` writes the dashboard's data files.

**Control flow stays deterministic**, exactly as in the original design: the LLM produces content at fixed points, and every routing decision (`route_after_analysis`, `route_after_validation`) is a plain Python function reading state, never the model choosing what runs next.

### Tools

Three explicit tools, satisfying "tool usage beyond the LLM itself":

| Tool | What it does | Called by |
|---|---|---|
| `tool_search` | Semantic search over the ChromaDB knowledge repository — embeds the query, retrieves top-k documents by cosine similarity | `retrieve` |
| `tool_llm` | Backend-agnostic LLM call — reads `LLM_BACKEND` from `.env`, currently Groq/`gpt-oss-20b` | `plan_market`, `analyze_*`, `plan_recommend`, `brief`, `recommend` |
| `tool_validate` | Deterministic Python rule-checking — verifies exact evidence count and valid rating values, independent of the LLM | `validate` |

The LLM is one tool among three, not the entire system. The graph's edges decide *which* node runs *in what order*, rather than wrapping a single LLM call.

### Autonomous decision-making and retry loop

After `validate`, `route_after_validation` makes an explicit decision — and it distinguishes *why* validation failed, not just *whether* it failed:

- **Validation passes** (and at least one recommendation was actually produced) -> `finalize` with `status="validated"`
- **The problem was evidence-shaped** (wrong evidence count, or citing something not in the pool) **and a retrieval pass remains** -> loop back to `retrieve` with a wider `n_results`, not just `recommend` — something a linear retry loop can't do, because it has no way to reach back into an earlier stage
- **Any other problem, and attempts remain** (up to 3) -> retry `recommend`, with the specific validation failures fed back into the prompt as corrective feedback
- **Budget exhausted, or nothing was ever produced** -> `finalize` with `status="flagged_for_review"`, never silently presented as if it passed

This was measured directly during development, not just designed on paper: one real run hit Groq's free-tier rate limit exactly when it reached `recommend` (the largest prompt in the pipeline, arriving after six other LLM calls had already spent part of the per-minute budget). All three retry attempts came back empty, and the graph correctly reported `status="flagged_for_review"` instead of the false `"validated"` a naive empty-list check would have produced. The very next run, with the same code, succeeded cleanly on the first attempt: `plan_source: llm`, 4/4/4 risks/opportunities/trends, 3/3 recommendations passed, `status="validated"`. Every attempt — success or failure — is logged to `data/agent_log.json` (goal, both plans, validation report, retry/retrieval counts, final status, full node trace) as an auditable record.

---

## Design Decisions

**Why DuckDuckGo over Google or direct site scraping**
Google actively blocks automated search requests, and a direct attempt to scrape Lufthansa's own website returned a 403 Forbidden error. DuckDuckGo's `ddgs` library is purpose-built for automated search and does not block this kind of access.

**Why both English and German sources**
Lufthansa is a German company. A meaningful share of its richest content — financial reports, competitive analysis, regulatory and union matters — is published in German first or only in German. Using German search queries and German Wikipedia surfaces content that an English-only collection would miss entirely.

**Why a multilingual embedding model instead of the brief's recommended English-only models**
The brief recommends `BAAI bge-base-en-v1.5`, `BAAI bge-small-en-v1.5`, and `all-MiniLM-L6-v2` — all explicitly English-only models (note the `-en-` in two of the names). Since the collected data is a genuine mix of English and German, an English-only model would fail to properly represent the meaning of German documents during semantic search. `paraphrase-multilingual-MiniLM-L12-v2` was chosen as the natural multilingual variant of the same MiniLM family the brief recommends, preserving the spirit of the recommendation while correctly handling the actual data.

**Why cosine similarity over Euclidean distance**
Collected documents vary enormously in length — from short titles to full Wikipedia extracts. Euclidean distance is sensitive to vector magnitude, which is influenced by document length, and would incorrectly treat longer documents as "further away" even when they share the same meaning. Cosine similarity measures only the angle between vectors, ignoring length, making it the correct choice for a corpus with highly variable document lengths.

**Why an open-weight model over a paid commercial LLM API**
The brief explicitly disallows OpenAI, Anthropic, Gemini, and any paid commercial LLM API as the reasoning engine. That requirement is about the *model* not being closed/proprietary, not about where it physically runs — so `tool_llm` is built backend-agnostic (`LLM_BACKEND=ollama` for a fully local model, or `LLM_BACKEND=openai_compatible` for any hosted OpenAI-compatible endpoint), and the model itself just needs to be open-weight either way.

**Why `openai/gpt-oss-20b` via Groq, specifically**
This took real measurement, not a single choice up front. Four combinations were tried and tested against actual prompts from this pipeline:

| Backend / model | On paper | In practice |
|---|---|---|
| Groq / `qwen/qwen3.6-27b` | Best multilingual family (Qwen), free tier that doesn't expire | A reasoning model — its `<think>` block plants a stray `{` in the output that breaks naive JSON extraction, and it hard-failed ~80% of real `recommend`-shaped calls even after fixing that |
| NVIDIA / `mistral-large-2-instruct` | Strong European-language focus (FR/DE/ES/IT) | Blocked outright (HTTP 404) — some partner-hosted models on `build.nvidia.com` need a separate license acceptance on their site before an API key can call them |
| NVIDIA / `meta/llama-3.3-70b-instruct` | Officially supports German | Free-tier capacity contention — a `503 ResourceExhausted` on the first call, then a request that never returned inside 90 seconds |
| **Groq / `openai/gpt-oss-20b`** | Not a dedicated multilingual specialist | **The only one of the four that responded successfully, cleanly, and quickly on every real test** — including fluent German output |

`gpt-oss-20b` won on reliability, which mattered more in practice than a marginally better multilingual benchmark score on a model that fails half its calls. Because the backend is config, not code, switching back to any of the above is a three-line `.env` change, not a rewrite — see `notebooks/agent_graph.ipynb`'s `tool_llm` for the specific fixes (no `response_format: json_object`, `<think>`-stripping, one retry on rate-limit) that came out of this testing and that carry over to whichever backend is configured.

**Why filtering for relevance happens after collection, not instead of broad collection**
RSS feeds from general aviation sources return many articles unrelated to Lufthansa specifically (e.g., about other airlines). Rather than relying on narrow collection alone, documents are collected broadly and then explicitly filtered by checking for mentions of Lufthansa or its subsidiaries — ensuring the final knowledge base is genuinely focused on the company being analyzed.

**Why the agent layer is one state graph instead of two agent classes**
An earlier version of this project split responsibility into two Python classes — `MarketAnalysisAgent` and `RecommendationAgent` — matching the assignment's explicit phrasing (an agent for market analysis, an agent for recommendation). The current graph keeps that same conceptual split visible as distinct groups of nodes (`plan_market`/`retrieve`/`analyze_*` vs. `plan_recommend`/`brief`/`recommend`/`validate`), but expressed as graph structure instead of object boundaries. That change wasn't cosmetic: it's what makes an evidence-shaped validation failure route back to `retrieve` specifically, rather than only to `recommend` — the two classes' method-call boundary made that reach-back impossible; a `StateGraph` edge makes it a one-line addition.

**Why LangGraph over plain Python classes**
The two-class design above kept every decision in an `if` statement, which was explicit but had a real ceiling: a validation failure could only retry the one method it happened inside. `route_after_validation` needing to send *different kinds* of failure to *different earlier stages* (evidence problems back to `retrieve`, everything else back to `recommend`) is naturally a graph with more than one edge out of `validate`, not a deeper nesting of `if`/`else`. LangGraph's `StateGraph` gives that directly — conditional edges are still plain Python functions reading state, so nothing about "every agent decision inspectable and explainable" was given up — plus a `join_analysis` node for safe parallel fan-out/fan-in (see [AI Agent Layer](#ai-agent-layer)) and a SQLite checkpointer for crash recovery, neither of which the class-based version had.

**Why validation is rule-based, not LLM-based**
An LLM checking its own or another LLM's output is still text generation, not verification — it offers no guarantee of catching real formatting errors. `tool_validate` uses deterministic Python rules (exact evidence count, valid rating values) so that a given output always produces the same pass/fail result, independent of model randomness.

**Why the dashboard reads pre-computed results rather than calling the LLM live for every section**
LLM inference on local hardware can be slow and is sensitive to available memory. Pre-computing the agent layer's output ahead of time, then having the dashboard simply read and display the saved results, ensures the dashboard loads quickly and reliably. The separate **Live Strategic Query** feature demonstrates the same underlying retrieval-and-reasoning pipeline working in real time, on demand, without compromising the reliability of the core dashboard sections.

**Why Live Strategic Query has a relevance gate before the LLM ever sees the question**
ChromaDB always returns its five closest documents, even when nothing is actually close — asking about Tesla or a pizza recipe without a check would still hand the model five loosely-related Lufthansa documents, and it would confidently stitch together a "Lufthansa angle" instead of admitting the question isn't covered. `live_search_and_recommend` in `app.py` checks the closest match's cosine distance before calling the LLM at all: calibrated against this collection, on-topic questions (risks, CEO strategy, financials) land their closest match at 0.28–0.43, while off-topic ones (Tesla, pizza recipes, football) never got closer than 0.67. Anything above a 0.55 cutoff short-circuits to a plain "that's not covered" message — zero evidence shown, zero model call made, so there's nothing left for the LLM to hallucinate from.

---

## Project Structure

```
lufthansa_intelligence_langgraph/
├── notebooks/
│   ├── data_collection.ipynb        # Task 1: Live data collection
│   ├── processing.ipynb             # Task 2 + 3: Knowledge repository + processing
│   ├── sentiment_analysis.ipynb     # Sentiment Analysis
│   └── agent_graph.ipynb            # AI Agent Layer: LangGraph state graph
├── data/                            # Saved outputs (documents, intelligence, sentiment, recommendations, agent_log.json)
├── storage/
│   ├── chromadb/                    # Persistent vector database
│   └── agent_checkpoints.sqlite     # LangGraph checkpointer - resumes an interrupted run
├── assets/                          # Dashboard images
├── app.py                           # Streamlit Executive Intelligence Dashboard
├── requirements.txt
├── .env                             # API keys (not committed to GitHub)
└── README.md
```

---

## How to Run

1. Clone the repository and create a virtual environment
2. Install dependencies: `pip install -r requirements.txt`
3. Set up `.env` in the project root:
   ```
   HF_TOKEN=your_huggingface_token
   LLM_BACKEND=openai_compatible
   OPENAI_BASE_URL=https://api.groq.com/openai/v1
   OPENAI_API_KEY=your_groq_api_key      # free, no card, from console.groq.com
   LLM_MODEL=openai/gpt-oss-20b
   ```
   To run fully locally instead, install [Ollama](https://ollama.com), pull a model (`ollama pull llama3.1:8b`), and set `LLM_BACKEND=ollama` — `tool_llm` reads this at runtime, no code changes needed either way.
4. Run the notebooks in order — `data_collection` -> `processing` -> `sentiment_analysis` -> `agent_graph` — to collect data, build the knowledge repository, classify sentiment, and run the agent layer
5. Launch the dashboard: `streamlit run app.py`

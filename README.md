# FinQuery

[![CI](https://github.com/EyaNajlaoui/finquery/actions/workflows/ci.yml/badge.svg)](https://github.com/EyaNajlaoui/finquery/actions/workflows/ci.yml)

**An Agentic RAG system for financial document analysis, combining hybrid retrieval, grounded answers, financial calculations, and page-level citations.**

FinQuery transforms financial reports into searchable knowledge. Upload annual reports, SEC filings (10-K, 10-Q, 8-K), or earnings releases, ask questions in natural language, and receive answers grounded in the source documents.

Unlike a basic document chatbot, FinQuery combines dense and keyword retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and a tool-calling agent capable of conducting multiple searches and performing financial calculations through a safe calculator.

Every answer is designed to be traceable: numerical claims are linked to their source pages, and the system explicitly acknowledges when the available evidence is insufficient.

**Live demo:** [FinQuery – Streamlit App](https://finquery-eya-najlaoui.streamlit.app/)

![FinQuery – Answer interface showing cited financial information and agent execution steps](docs/images/app_answer.png)

---

## Key results

FinQuery was evaluated using a fixed development/test split derived from [FinanceBench](https://github.com/patronus-ai/financebench).

### Retrieval performance

<details>
<summary><strong>Development set – 20 questions</strong></summary>

| Retrieval method | Corpus Recall@1 | Corpus Recall@4 | Corpus MRR@10 |
|---|---:|---:|---:|
| Dense search | 0.30 | 0.55 | 0.47 |
| BM25 | 0.25 | 0.25 | 0.30 |
| Hybrid (RRF) | 0.40 | 0.60 | 0.53 |
| **Hybrid + reranking** | **0.60** | **0.65** | **0.65** |

The hybrid retrieval and reranking pipeline achieved twice the Recall@1 of dense search on the development set.

</details>

<details>
<summary><strong>Held-out test set – 30 questions</strong></summary>

| Retrieval method | Corpus Recall@1 | Corpus Recall@4 | Corpus MRR@10 |
|---|---:|---:|---:|
| Dense search | 0.30 | **0.50** | 0.40 |
| BM25 | 0.10 | 0.20 | 0.16 |
| Hybrid (RRF) | 0.17 | 0.45 | 0.32 |
| Hybrid + reranking | 0.30 | 0.42 | 0.40 |

The reranking configuration selected on the development set did not outperform dense search on test Recall@4. This highlights the importance of evaluating retrieval strategies on held-out data rather than relying exclusively on development performance.

</details>

### Agent vs. single-pass RAG

Development-set comparison using the same LLM (`gpt-oss-20b`) and the first 10 questions:

| Metric | Single-pass RAG | Agent |
|---|---:|---:|
| Correct answers | 50% | **80%** |
| Score (partial = 0.5) | 0.55 | **0.80** |
| Evidence reached the LLM | 70% | **90%** |
| Evidence page cited | 50% | **70%** |
| Refusals | 20% | 10% |
| Retrieval / generation errors | 3 / 2 | **0 / 2** |
| Average prompt tokens | 2,488 | 10,036 |
| Average response time | 14 s | 72 s |

The agent resolved three retrieval-related failures by decomposing questions into smaller searches for individual financial metrics and their underlying components.

This improvement comes with a higher token and latency cost.

### Additional evaluation observations

- **Numerical accuracy:** 100% on the evaluated computed-metric subset, using a 1% tolerance.
- **Evidence coverage:** 100% of the 23 development evidence passages were found in parsed pages.
- **Chunk coverage:** 89% of development evidence passages were contained within a single 150-word chunk.

*Evaluation sets are relatively small. Results should be interpreted as experimental observations rather than broad performance guarantees.*

---

## Features

- **Financial document ingestion:** Upload PDF, TXT, and Markdown documents. Extract, clean, chunk, and index their contents.
- **Document metadata detection:** Automatically identify company, document type, and fiscal year using an LLM.
- **Hybrid retrieval:** Combine semantic embeddings and BM25 keyword search using Reciprocal Rank Fusion.
- **Cross-encoder reranking:** Improve the ordering of retrieved evidence before generation.
- **Two answering modes:**
  - **Fast:** One hybrid retrieval pass followed by answer generation.
  - **Agent:** Iterative searches and financial calculations using dedicated tools.
- **Document-level filtering:** Select which uploaded documents and benchmark filings are available to the search process.
- **Grounded answers:** Generate responses from retrieved document evidence rather than relying solely on the LLM's internal knowledge.
- **Page-level citations:** Link numerical claims to document pages and flag citations that do not correspond to pages provided to the model.
- **Financial calculations:** Calculate ratios and financial metrics using a restricted arithmetic engine.
- **Evaluation dashboard:** Inspect retrieval performance and answer quality.
- **Source inspection:** Review the pages and supporting text used to generate an answer.

![FinQuery – Evaluation dashboard](docs/images/app_evaluation.png)

---

## Architecture

```mermaid
flowchart TB
    subgraph ING["Document ingestion"]
        A["PDF / TXT / MD uploads"]
        B["FinanceBench document library"]
        C["Parsing and page cleaning"]
        D["Metadata detection"]
        E["Chunking and context enrichment"]
        A --> C
        B --> C
        C --> D --> E
    end

    subgraph IDX["Indexing"]
        F[("Qdrant vector index")]
        G["BM25 index"]
        E --> F
        E --> G
    end

    subgraph AG["Retrieval and agentic reasoning"]
        H["Groq LLM agent"]
        I["Search filings tool"]
        J["Dense + BM25 retrieval"]
        K["RRF fusion"]
        L["Cross-encoder reranking"]
        M["Page-level context assembly"]
        N["Safe financial calculator"]

        H --> I --> J
        F --> J
        G --> J
        J --> K --> L --> M --> H
        H --> N --> H
    end

    M --> O["Grounded answer"]
    H --> O
    O --> P["Answer with page-level citations"]
```

## Technical implementation

### 1. Document ingestion

The ingestion pipeline transforms financial documents into structured, page-aware text.

| Design decision | Rationale |
|---|---|
| `pdfplumber` for text and table extraction | Preserve table rows and financial values in a readable structure. |
| Header and footer cleaning | Remove repeated page elements without discarding financial table content. |
| Page-aware chunking | Keep chunks within page boundaries to support precise citations. |
| Context-enriched chunks | Include company, document type, fiscal year, page, and section information. |
| Full-page text preservation | Retrieve small chunks for search while providing surrounding page context to the LLM. |

**Ingestion validation:** All 23 evidence passages in the development set were found in the parsed pages. 89% were contained within one 150-word chunk.

### 2. Indexing

- **Embedding model:** `BAAI/bge-small-en-v1.5`.
- Query instructions are applied to queries, while document passages are encoded without the query instruction.
- **Vector database:** Qdrant.
- **Keyword retrieval:** BM25.
- Content hashes and stable chunk identifiers support incremental indexing.
- Uploaded documents use a separate collection from the benchmark library.
- Metadata filters restrict retrieval to the documents selected by the user.

### 3. Hybrid retrieval and reranking

The retrieval pipeline combines complementary search strategies:

1. Dense retrieval identifies semantically related passages.
2. BM25 retrieves passages matching important keywords and financial terminology.
3. Reciprocal Rank Fusion combines both result rankings.
4. A cross-encoder reranks the fused candidates.
5. Relevant pages and their surrounding content are assembled for generation.

**Chunk-size experiment**

| Chunk size / overlap | Number of chunks | Above 512 tokens | Corpus Recall@4 | Corpus MRR@10 |
|---|---:|---:|---:|---:|
| **150 / 30** | 5,373 | 3 | 0.65 | **0.65** |
| 250 / 50 | 3,332 | 44 | 0.70 | 0.60 |
| 400 / 80 | 2,236 | 646 | 0.65 | 0.55 |

The 150/30 configuration was selected based on its MRR performance, low truncation rate, and reduced context size.

### 4. Grounded generation and citations

The generation pipeline focuses on evidence-based financial answers.

- Retrieved chunks are enriched with neighboring content from the same page.
- Financial statements retain their surrounding table headers and column context.
- Prompt instructions require factual answers based on supplied evidence.
- Numerical claims must include document and page citations.
- Calculations must expose their formulas and inputs.
- Fiscal years and units are checked against the source context.
- A predefined refusal response is used when the required information is unavailable.

Citation validation compares generated references against the pages actually supplied to the model. Invalid or unsupported page references are flagged.

### 5. Agentic workflow

The agent uses two tools:

| Tool | Responsibility |
|---|---|
| `search_filings(query, doc_name?)` | Execute the complete hybrid retrieval and reranking pipeline. |
| `calculate(expression)` | Perform restricted arithmetic operations through a safe expression evaluator. |

The agent can decompose complex financial questions into multiple searches, retrieve the relevant inputs, and calculate the requested metric.

**Execution guardrails:**

- Maximum of six agent turns.
- Restricted arithmetic parsing using Python's `ast` module.
- Per-search and per-question context budgets.
- Tool errors returned to the agent for correction.
- Citation validation against retrieved evidence.
- Document selection enforced through retrieval filters.

---

## Evaluation methodology

FinQuery uses [FinanceBench](https://github.com/patronus-ai/financebench), a benchmark for evaluating LLM performance on financial questions grounded in public-company filings.

The evaluation uses a fixed split:

- **Development:** 20 questions, used for experiments and configuration selection.
- **Test:** 30 held-out questions, used for final evaluation.

### Retrieval evaluation

Retrieval is evaluated using:

- Recall@1 and Recall@4.
- Mean Reciprocal Rank (MRR@10).
- Corpus-wide retrieval across the document library.
- Document-restricted retrieval within the relevant filing.

A retrieval is considered successful when a retrieved chunk originates from the benchmark's evidence page.

### Answer evaluation

Answer quality is assessed using an LLM judge comparing generated responses with FinanceBench analyst answers.

Grades are classified as:

- Correct.
- Partially correct.
- Incorrect.

Additional programmatic checks evaluate:

- Numerical agreement, with a 1% tolerance.
- Citation validity.
- Whether the expected evidence reached the LLM.
- Retrieval and generation errors.

The same LLM is used for answer generation and judging in the reported comparison. This introduces a potential evaluation bias, so the scores should not be interpreted as independent human-validated accuracy.

---

## Engineering and reliability

| Area | Implementation |
|---|---|
| API reliability | Rate-limit retries and fallback model handling. |
| Reproducibility | Cached evaluation results with configuration and prompt signatures. |
| Error handling | JSON-mode fallback and graceful handling of invalid model outputs. |
| Monitoring | Structured query and upload logs, including latency, tokens and citation errors. |
| Security | Restricted calculator, HTML escaping and API keys stored outside source code. |
| Privacy | Session-scoped document access and temporary upload storage. |
| Index isolation | Separate Qdrant collection for uploaded documents. |
| Testing | 81 unit tests using an in-memory Qdrant setup. |
| Code quality | Ruff checks integrated into GitHub Actions. |
| Deployment | Streamlit Community Cloud and Docker Compose for self-hosting. |

---

## Technology stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM inference | Groq API – `gpt-oss-20b` |
| Embeddings | BGE Small English v1.5 |
| Retrieval | Dense search, BM25, RRF |
| Reranking | Cross-Encoder |
| Vector database | Qdrant |
| PDF processing | pdfplumber |
| Interface | Streamlit |
| Testing | Pytest |
| Code quality | Ruff |
| Deployment | Docker, Docker Compose, Streamlit Community Cloud |

---

## Quickstart

### Requirements

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)
- Docker (optional)

### 1. Clone the repository

```bash
git clone https://github.com/EyaNajlaoui/finquery.git
cd finquery
```

### 2. Create an environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

### 4. Configure the API key

```bash
# macOS / Linux
cp .env.example .env

# Windows
copy .env.example .env
```

Add your key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Prepare the sample library (optional)

The repository includes the prebuilt sample index for the online demo. To rebuild the benchmark library locally:

```bash
python scripts/download_data.py
python scripts/ingest.py
python scripts/build_index.py
```

### 6. Launch the application

```bash
streamlit run app/Home.py
```

Open `http://localhost:8501`.

---

## Docker deployment

FinQuery also supports a self-hosted setup using Docker Compose and a Qdrant server.

```bash
cp .env.example .env
```

Configure `GROQ_API_KEY` in `.env`, then run:

```bash
docker compose up --build
```

To build the sample library index:

```bash
docker compose run --rm app python scripts/build_index.py
```

The application is available at `http://localhost:8501`.

---

## Command-line usage

Ask a question using the single-pass RAG pipeline:

```bash
python scripts/ask.py "What were Costco's total assets at the end of FY2021?"
```

Use the agentic workflow:

```bash
python scripts/ask.py "Has AMCOR's quick ratio improved or declined between FY2023 and FY2022?" --agent
```

Evaluate retrieval:

```bash
python scripts/eval_retrieval.py
```

Evaluate answer generation:

```bash
python scripts/eval_generation.py --system agent
```

Run quality checks:

```bash
pytest
ruff check .
```

---

## Project structure

```text
finquery/
├── app/
│   ├── Home.py
│   ├── views/
│   └── ui.py
├── config/
│   └── settings.yaml
├── data/
│   ├── eval/
│   ├── documents.jsonl
│   ├── processed/
│   └── qdrant/
├── docs/
│   └── images/
├── results/
├── scripts/
├── src/
│   └── finquery/
│       ├── ingestion/
│       ├── retrieval/
│       ├── generation/
│       ├── agent/
│       ├── tools/
│       ├── evaluation/
│       └── data/
├── tests/
├── Dockerfile
├── docker-compose.yml
└── .github/
    └── workflows/
        └── ci.yml
```

## Limitations

- Evaluation uses relatively small development and test sets; broader testing is needed to establish general performance.
- LLM-based answer grading may introduce evaluator bias.
- Scanned PDFs require OCR, which is not currently implemented.
- Answer quality on arbitrary user-uploaded documents has not been benchmarked.
- The public demo relies on the availability and usage limits of the external LLM API.
- Agentic execution requires more tokens and time than single-pass RAG.

## Disclaimer

FinQuery is an educational and analytical project designed to explore AI-powered financial document understanding.

Its outputs may contain errors and should always be verified against the original documents. FinQuery does not provide investment advice or replace professional financial analysis.

## License

- **Source code:** [MIT License](LICENSE).
- **Evaluation data:** Derived from FinanceBench, subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

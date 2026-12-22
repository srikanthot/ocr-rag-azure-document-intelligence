# OCR RAG with Azure AI Document Intelligence

[![ci](https://github.com/srikanthot/ocr-rag-azure-document-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/srikanthot/ocr-rag-azure-document-intelligence/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![docker](https://img.shields.io/badge/docker-ready-2496ED) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

A question-answering API over real-world PDFs: scanned forms, handwritten notes, tables and diagrams, not just clean text. Documents are read with **Azure AI Document Intelligence** (layout model), indexed in **Azure AI Search** (hybrid keyword + vector with the semantic ranker), and answered by **Azure OpenAI** with page-level citations. If the manuals do not support an answer, the API says "I don't know based on the available manuals."

Everything also runs offline (Tesseract OCR, a local index and an extractive answerer), which is how the tests and CI run.

## What is implemented

| Area | Details |
|---|---|
| **OCR ingestion (Azure)** | `ingestion/extract_docintel.py` calls `prebuilt-layout` and maps the result to chunks: page headers/footers/numbers dropped, paragraphs grouped by section heading, tables turned into one Markdown chunk plus one chunk per row with the header repeated, figures turned into caption + inner text, **handwritten** text flagged, per-page OCR confidence recorded. |
| **Figure captions** | `--caption-figures` crops each figure by its bounding polygon and asks an Azure OpenAI vision deployment for a factual description (stored in `image_caption`). |
| **OCR ingestion (offline)** | `ingestion/extract_local.py`: PyMuPDF text and tables for native pages; Tesseract for image-only pages after erasing table ruling lines. |
| **Indexing** | `ingestion/index_manuals.py` embeds chunks (Azure OpenAI) and upserts them to Azure AI Search (`infra/search-index.json`: vector field, semantic configuration). |
| **Retrieval** | Hybrid BM25 + vector search fused with RRF and reordered by the semantic ranker. Relevance for the grounding gate is the reranker score normalised to 0-1. |
| **Grounding** | The answer is generated only when the top result clears `MIN_GROUNDED_SCORE`; citations must map to retrieved chunks or the model is re-prompted once; confidence is high / medium / low. |
| **API** | FastAPI `/chat` and `/health`; API-key (POC) or Microsoft Entra ID (managed identity) auth; audit records to Cosmos DB without question content; Power Apps-friendly JSON; static chat page. |
| **Offline mode** | `SEARCH_BACKEND=local` (BM25 over the chunks file, coverage-based relevance) and `LLM_PROVIDER=mock` (extractive answers cited as `[Source N]`). |

A note on the grounding threshold: Azure AI Search hybrid scores are Reciprocal Rank Fusion values, which top out around 0.033. An earlier version compared that raw score with a 0.7 threshold, so every Azure query was refused. Retrieval now requests the semantic ranker and gates on its normalised score (`SearchResult.relevance`), with a normalised RRF score as fallback; see `tests/test_relevance.py`.

## Architecture

```mermaid
flowchart TD
  PDF[PDFs: text, scans, handwriting, tables, figures] --> DI[Document Intelligence prebuilt-layout<br/>or Tesseract offline]
  DI --> CH[Chunks: sections, table rows, figures, OCR confidence, handwriting flag]
  CH --> V[Figure captions: Azure OpenAI vision, optional]
  CH --> IDX[(Azure AI Search<br/>hybrid + vector + semantic ranker)]
  Q[Question] --> API[FastAPI /chat<br/>API key or Entra ID]
  API --> RET[Hybrid retrieval] --> IDX
  RET --> G{Relevance gate}
  G -->|weak| NA["I don't know based on the available manuals."]
  G -->|ok| GEN[Azure OpenAI: grounded answer with Source N citations]
  GEN --> CIT[Citation validation and confidence]
  API --> AUD[(Cosmos DB audit log)]
```

## Run it offline (2 minutes)

```bash
git clone https://github.com/srikanthot/ocr-rag-azure-document-intelligence.git
cd ocr-rag-azure-document-intelligence
python -m venv .venv && source .venv/bin/activate
make setup                     # needs Tesseract: apt install tesseract-ocr / brew install tesseract
make demo                      # sample PDFs (one scanned) -> OCR -> chunks -> API on :8000

curl -s localhost:8000/chat -H 'X-API-KEY: dev-key' -H 'content-type: application/json' \
  -d '{"question": "What was the voltage of cell 17?"}'
```

Sample answers from the offline demo (`samples/make_samples.py` writes a native battery-maintenance manual and a skewed, noisy scanned inspection form):

| Question | Answer (abridged) | Cited |
|---|---|---|
| What is the float voltage per cell? | 2.25 volts per cell, 135 VDC for the 60-cell string | manual p.1 |
| What was the voltage of cell 17? | Cell 17: 2.11 V, specific gravity 1.190 (from the OCR'd scan) | form p.1 |
| How often is specific gravity checked? | Quarterly, limit 1.200 to 1.225; wear a face shield and gloves | manual p.1 |
| Who won the world cup? | I don't know based on the available manuals. | none |

Offline retrieval is lexical, so a paraphrase with no shared words ("What PPE is needed...?" vs. "face shield and gloves") is declined; Azure vector search covers that.

## Run it on Azure

```bash
cp .env.example .env      # Document Intelligence, Azure OpenAI, AI Search, optional Cosmos DB
make ingest-docintel      # PDFs in ./manuals -> Document Intelligence -> chunks (+ figure captions)
make index                # embeddings + upsert to Azure AI Search
uvicorn app.main:app --port 8000
```

Deployment to Azure App Service (ACR image, health check) is in `.github/workflows/deploy.yml`, run on demand because it needs Azure credentials. `docs/` covers resources, search index, auth, audit logging, App Service and Power Apps integration.

## Tests

46 tests (`pytest`), all offline:
* Document Intelligence mapping against a recorded `prebuilt-layout` result (`tests/fixtures/layout_result.json`): headers/footers dropped, table rows with headers, figure text, handwriting flag, page confidence
* Tesseract path on the generated scanned form
* grounding, citation extraction and confidence rules
* relevance normalisation for reranker and RRF scores
* the full API with offline backends: auth, cited answer, refusal

## License

MIT

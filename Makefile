.PHONY: setup demo serve ingest-docintel index test lint fmt

PY ?= python

setup:
	$(PY) -m pip install -r requirements.txt

demo:             ## sample PDFs -> local OCR/chunking -> offline API on :8000
	$(PY) samples/make_samples.py
	$(PY) -m ingestion.build_chunks --input samples/pdfs --output ingestion/output/chunks.json --engine local
	SEARCH_BACKEND=local LLM_PROVIDER=mock API_KEY=dev-key AUDIT_ENABLED=false uvicorn app.main:app --port 8000

ingest-docintel:  ## PDFs in ./manuals -> Azure AI Document Intelligence -> chunks
	$(PY) -m ingestion.build_chunks --input manuals --output ingestion/output/chunks.json --engine docintel --caption-figures

index:            ## embed and upload the chunks to Azure AI Search
	$(PY) -m ingestion.index_manuals --input ingestion/output/chunks.json

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .

fmt:
	ruff check --fix . && ruff format .

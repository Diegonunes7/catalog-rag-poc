# Catalog RAG PoC — Busca Semântica + Reranking Categórico

Prova de Conceito (PoC) de um motor de busca inteligente para catálogos de produtos (60 SKUs simulados de móveis e decoração), combinando **busca vetorial (`pgvector`)** com **reranking explicável** por categoria, cor, preço e termos-chave.

O objetivo é resolver o núcleo técnico de um agente de vendas sobre catálogos grandes: em vez de enviar centenas/milhares de SKUs diretamente para um LLM, o sistema recupera apenas os candidatos mais relevantes e ranqueia cada resultado com transparência (`rerank_reasons`).

## Arquitetura

```text
data/products.json (60 SKUs)
        │
        ▼
  src/ingest.py  ──► SentenceTransformers (all-MiniLM-L6-v2, 384d)
        │
        ▼
PostgreSQL 16 + pgvector (índice HNSW, distância de cosseno)
        │
        ▼
  src/search.py  ──► Busca vetorial Top-20 + filtro de preço
        │            + reranking (categoria, cor e termos lexicais)
        ▼
   src/api.py    ──► FastAPI (/health e /search)
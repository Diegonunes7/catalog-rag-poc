from fastapi import FastAPI, Query
from src.search import search_products

app = FastAPI(title="Catalog RAG PoC", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search(
    q: str = Query(..., min_length=2),
    max_price: float | None = Query(default=None, gt=0),
    color: str | None = Query(default=None),
    top_k: int = Query(default=5, ge=1, le=20),
):
    results = search_products(query=q, max_price=max_price, color=color, top_k=top_k)
    return {"query": q, "count": len(results), "results": results}
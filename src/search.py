from functools import lru_cache
import unicodedata
from psycopg.rows import dict_row
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from src.config import DATABASE_URL, EMBEDDING_MODEL

CATEGORY_KEYWORDS = {
    "Sofás": ["sofa", "chaise", "retratil", "reclinavel", "namoradeira", "sofa-cama"],
    "Mesas": ["mesa", "jantar", "escrivaninha", "bistro", "aparador"],
    "Cadeiras": ["cadeira", "poltrona", "banqueta", "presidente", "gamer"],
    "Guarda-Roupas": ["guarda-roupa", "guarda roupa", "roupeiro", "armario", "comoda", "closet"],
    "Racks e Estantes": ["rack", "painel", "estante", "tv", "home theater", "livreiro"],
}

LEXICAL_BOOST_TERMS = [
    "ergonomica", "mesh", "retratil", "d33", "50 polegadas", "65 polegadas",
    "veludo", "linho", "compacto", "apartamento",
]


def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def infer_category(query: str) -> str | None:
    q = normalize_text(query)
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return category
    return None


def search_products(
    query: str,
    max_price: float | None = None,
    color: str | None = None,
    top_k: int = 5,
    candidates: int = 20,
    min_score: float = 0.25,
) -> list[dict]:
    model = get_model()
    query_vec = model.encode([query], normalize_embeddings=True)[0].tolist()
    inferred_category = infer_category(query)
    norm_query = normalize_text(query)

    sql = """
    SELECT
        id, sku, name, category, subcategory, color, material, dimensions, price, description,
        1 - (embedding <=> %s::vector) AS vector_score
    FROM products
    WHERE (%s::numeric IS NULL OR price <= %s::numeric)
    ORDER BY embedding <=> %s::vector
    LIMIT %s;
    """

    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, (query_vec, max_price, max_price, query_vec, candidates))
            rows = cur.fetchall()

    reranked = []
    target_color = normalize_text(color) if color else None

    for row in rows:
        base_score = float(row["vector_score"])
        if base_score < min_score:
            continue

        score = base_score
        reasons = [f"similaridade={base_score:.3f}"]

        if inferred_category and normalize_text(row["category"]) == normalize_text(inferred_category):
            score += 0.22
            reasons.append(f"categoria_match({inferred_category})")

        if target_color and row["color"] and target_color in normalize_text(row["color"]):
            score += 0.10
            reasons.append(f"cor_match({row['color']})")

        product_blob = normalize_text(
            f"{row['name']} {row['subcategory'] or ''} {row['material'] or ''} {row['description']}"
        )
        matched_terms = [
            term for term in LEXICAL_BOOST_TERMS
            if term in norm_query and term in product_blob
        ]
        if matched_terms:
            boost = min(0.04 * len(matched_terms), 0.12)
            score += boost
            reasons.append(f"termos_match({','.join(matched_terms)})")

        reranked.append({
            **row,
            "price": float(row["price"]),
            "final_score": round(score, 4),
            "rerank_reasons": reasons,
        })

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    return reranked[:top_k]
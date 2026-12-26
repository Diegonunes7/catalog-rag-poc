import json
from pathlib import Path
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from src.config import DATABASE_URL, EMBEDDING_MODEL

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "products.json"


def build_product_text(item: dict) -> str:
    return (
        f"{item['name']}. Categoria: {item['category']}. "
        f"Subcategoria: {item.get('subcategory', '')}. "
        f"Cor: {item.get('color', '')}. Material: {item.get('material', '')}. "
        f"Dimensões: {item.get('dimensions', '')}. Preço: R$ {item['price']}. "
        f"{item['description']}"
    )


def run_ingest() -> None:
    products = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [build_product_text(p) for p in products]
    embeddings = model.encode(texts, normalize_embeddings=True)

    sql = """
    INSERT INTO products (
        id, sku, name, category, subcategory, color, material, dimensions, price, description, embedding
    ) VALUES (
        %(id)s, %(sku)s, %(name)s, %(category)s, %(subcategory)s, %(color)s,
        %(material)s, %(dimensions)s, %(price)s, %(description)s, %(embedding)s
    )
    ON CONFLICT (sku) DO UPDATE SET
        name = EXCLUDED.name,
        category = EXCLUDED.category,
        subcategory = EXCLUDED.subcategory,
        color = EXCLUDED.color,
        material = EXCLUDED.material,
        dimensions = EXCLUDED.dimensions,
        price = EXCLUDED.price,
        description = EXCLUDED.description,
        embedding = EXCLUDED.embedding;
    """

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for product, emb in zip(products, embeddings):
                payload = {**product, "embedding": emb.tolist()}
                cur.execute(sql, payload)
        conn.commit()

    print(f"Ingestão concluída: {len(products)} produtos indexados.")


if __name__ == "__main__":
    run_ingest()
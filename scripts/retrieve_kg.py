
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(r"D:\AgroLLM")

KG_DIR = ROOT / "data" / "knowledge_graph"

FIELD_STATS_FILE = (
    ROOT / "field_statistics" / "field_statistics.json"
)

KG_FILE = KG_DIR / "kg_sentence_corpus.csv"

OUTPUT_DIR = ROOT / "kg_retrieval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "field_kg_retrieval.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

TOP_K = 5


# ============================================================
# 2. LOAD FIELD STATISTICS
# ============================================================

with open(FIELD_STATS_FILE, "r", encoding="utf-8") as f:
    field_records = json.load(f)

print("Fields loaded:", len(field_records))


# ============================================================
# 3. LOAD KNOWLEDGE GRAPH SENTENCE CORPUS
# ============================================================

kg = pd.read_csv(KG_FILE)

if "text" not in kg.columns:
    raise ValueError("KG corpus must contain a 'text' column.")

kg["text"] = kg["text"].fillna("").astype(str)

# Remove empty sentences
kg = kg[kg["text"].str.strip() != ""].reset_index(drop=True)

print("KG sentences loaded:", len(kg))

print("Record types:")
print(kg["record_type"].value_counts(dropna=False))


# ============================================================
# 4. LOAD BGE MODEL
# ============================================================

model = SentenceTransformer(MODEL_NAME)

# Keep the same embedding dimension as the existing BGE space.
model.max_seq_length = 512


# ============================================================
# 5. EMBED KG SENTENCES
# ============================================================

kg_texts = kg["text"].tolist()

kg_embeddings = model.encode(
    kg_texts,
    batch_size=32,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("KG embedding shape:", kg_embeddings.shape)


# ============================================================
# 6. EMBED FIELD STATISTICS
# ============================================================

field_texts = [
    record["field_statistics"]
    for record in field_records
]

field_embeddings = model.encode(
    field_texts,
    batch_size=16,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Field embedding shape:", field_embeddings.shape)


# ============================================================
# 7. TOP-K SEMANTIC RETRIEVAL
# ============================================================

retrieval_results = []

for i, field_record in enumerate(field_records):

    field_id = field_record["field_id"]

    query_embedding = field_embeddings[i]

    # Cosine similarity because both sides are normalized.
    similarities = kg_embeddings @ query_embedding

    # Retrieve top-K KG sentences
    top_indices = np.argsort(similarities)[::-1][:TOP_K]

    retrieved_items = []

    for rank, idx in enumerate(top_indices, start=1):

        row = kg.iloc[int(idx)]

        def get_value(column):
            if column not in kg.columns:
                return None

            value = row[column]

            if pd.isna(value):
                return None

            return str(value)

        item = {
            "rank": rank,
            "similarity": round(float(similarities[idx]), 4),

            "sentence_id": get_value("sentence_id"),
            "record_id": get_value("record_id"),
            "record_type": get_value("record_type"),

            "text": get_value("text"),

            "node_type": get_value("node_type"),

            "source_node": get_value("source_node"),
            "relation": get_value("relation"),
            "target_node": get_value("target_node"),

            "source_ids": get_value("source_ids"),
            "evidence_status": get_value("evidence_status"),
        }

        # Include qualifiers if present in the corpus.
        if "qualifier" in kg.columns:
            item["qualifier"] = get_value("qualifier")

        retrieved_items.append(item)

    retrieval_results.append({
        "field_id": field_id,
        "retrieved_kg": retrieved_items
    })

    print(f"{field_id}: retrieved {len(retrieved_items)} KG entries")


# ============================================================
# 8. SAVE RETRIEVAL RESULTS
# ============================================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    json.dump(
        retrieval_results,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 9. DISPLAY SAMPLE
# ============================================================

print("\n" + "=" * 60)
print("KG RETRIEVAL COMPLETED")
print("=" * 60)

print("Total fields:", len(retrieval_results))
print("Top-K:", TOP_K)
print("KG sentences:", len(kg))
print("Output:", OUTPUT_FILE)

print("\nExample retrieval:\n")

print(
    json.dumps(
        retrieval_results[0],
        indent=4,
        ensure_ascii=False
    )
)

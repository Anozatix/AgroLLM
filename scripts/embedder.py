
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
KG_DIR = DATA_DIR / "knowledge_graph"
MODALITY_DIR = DATA_DIR / "modalities"
RGB_DIR = DATA_DIR / "rgb"

OUTPUT_DIR = ROOT / "embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-base-en-v1.5"

# Change these names if your actual CSV filenames differ.
FILES = {
    "soil": MODALITY_DIR / "soil_observations.csv",
    "weather": MODALITY_DIR / "weather_observations.csv",
    "geography": MODALITY_DIR / "geography_observations.csv",
    "crop_history": MODALITY_DIR / "crop_history.csv",
    "text": MODALITY_DIR / "text_observations.csv",
    "rgb_captions": RGB_DIR / "captions.csv",
    "kg_sentences": KG_DIR / "kg_sentence_corpus.csv",
    "kg_nodes": KG_DIR / "nodes.csv",
    "kg_edges": KG_DIR / "edges.csv",
}


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

print(f"Loading encoder: {MODEL_NAME}")

model = SentenceTransformer(MODEL_NAME)

print("Embedding dimension:", model.get_sentence_embedding_dimension())


# --------------------------------------------------
# 3. TEXT SERIALIZATION
# --------------------------------------------------

ID_COLUMNS = {
    "id", "field_id", "record_id", "node_id", "edge_id",
    "source_id", "target_id", "source_node_id",
    "target_node_id"
}

def clean_value(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in {"", "nan", "none", "null"}:
        return None

    return value


def row_to_text(row, source):
    """
    Convert one structured CSV record into a searchable
    natural-language document.
    """

    parts = []

    for column, value in row.items():

        if column.lower() in ID_COLUMNS:
            continue

        value = clean_value(value)

        if value is None:
            continue

        readable_column = column.replace("_", " ")

        parts.append(f"{readable_column}: {value}")

    return f"{source.replace('_', ' ')}. " + ". ".join(parts)


# --------------------------------------------------
# 4. SAVE EMBEDDINGS AND METADATA
# --------------------------------------------------
def save_embeddings(name, dataframe, texts, ids):

    valid_indices = [
        i for i, text in enumerate(texts)
        if isinstance(text, str) and text.strip()
    ]

    if not valid_indices:
        print(f"Skipping {name}: no valid text.")
        return

    valid_texts = [texts[i] for i in valid_indices]
    valid_ids = [ids[i] for i in valid_indices]

    print(f"\nEncoding {name}: {len(valid_texts)} records")

    vectors = model.encode(
        valid_texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    np.save(OUTPUT_DIR / f"{name}_embeddings.npy", vectors)

    metadata = dataframe.iloc[valid_indices].reset_index(drop=True).copy()
    metadata["record_id"] = valid_ids
    metadata["source"] = name
    metadata["text"] = valid_texts

    metadata.to_csv(
        OUTPUT_DIR / f"{name}_metadata.csv",
        index=False
    )

    print("Saved:", name)
    print("Shape:", vectors.shape)


# --------------------------------------------------
# 5. PROCESS MODALITY CSV FILES
# --------------------------------------------------

def process_modality(name, path):

    if not path.exists():
        print(f"\nFile not found, skipping: {path}")
        return

    df = pd.read_csv(path)

    if df.empty:
        print(f"Empty file, skipping: {path}")
        return

    # Find a field identifier where possible.
    id_column = next(
        (
            col for col in df.columns
            if col.lower() in {"field_id", "id"}
        ),
        None
    )

    if id_column:
        ids = df[id_column].astype(str).tolist()
    else:
        ids = [f"{name}_{i}" for i in range(len(df))]

    texts = [
        row_to_text(row, name)
        for _, row in df.iterrows()
    ]

    save_embeddings(name, df, texts, ids)


# --------------------------------------------------
# 6. PROCESS KG SENTENCE CORPUS
# --------------------------------------------------

def process_kg_sentences(path):

    if not path.exists():
        print("\nKG sentence corpus not found.")
        return

    df = pd.read_csv(path)

    if "text" not in df.columns:
        raise ValueError(
            "kg_sentence_corpus.csv must contain a 'text' column."
        )

    id_column = next(
        (
            col for col in df.columns
            if col.lower() in {"record_id", "id"}
        ),
        None
    )

    ids = (
        df[id_column].astype(str).tolist()
        if id_column
        else [f"kg_sentence_{i}" for i in range(len(df))]
    )

    texts = df["text"].fillna("").astype(str).tolist()

    save_embeddings("kg_sentences", df, texts, ids)


# --------------------------------------------------
# 7. PROCESS KG NODES AND EDGES
# --------------------------------------------------

def process_kg_table(name, path):

    if not path.exists():
        print(f"\nKG file not found: {path}")
        return

    df = pd.read_csv(path)

    id_column = next(
        (
            col for col in df.columns
            if col.lower() in {"node_id", "edge_id", "id"}
        ),
        None
    )

    ids = (
        df[id_column].astype(str).tolist()
        if id_column
        else [f"{name}_{i}" for i in range(len(df))]
    )

    texts = [
        row_to_text(row, name)
        for _, row in df.iterrows()
    ]

    save_embeddings(name, df, texts, ids)


# --------------------------------------------------
# 8. RUN PIPELINE
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== MODALITY EMBEDDINGS ==========")

    for name in [
        "soil",
        "weather",
        "geography",
        "crop_history",
        "text",
        "rgb_captions"
    ]:
        process_modality(name, FILES[name])

    print("\n========== KNOWLEDGE GRAPH EMBEDDINGS ==========")

    process_kg_sentences(FILES["kg_sentences"])

    process_kg_table("kg_nodes", FILES["kg_nodes"])
    process_kg_table("kg_edges", FILES["kg_edges"])

    print("\n========== COMPLETE ==========")
    print("All available text-based embeddings saved to:")
    print(OUTPUT_DIR)

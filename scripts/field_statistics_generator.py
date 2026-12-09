
from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(r"D:\AgroLLM")

DATA_DIR = ROOT / "data" / "modalities"
DESCRIPTION_DIR = ROOT / "description_embeddings"
EMBEDDING_DIR = ROOT / "modality_embeddings"

MANIFEST_FILE = DATA_DIR / "field_manifest.csv"

OUTPUT_DIR = ROOT / "field_statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "field_statistics.json"


# ============================================================
# 2. MODALITY CONFIGURATION
# ============================================================

MODALITIES = {
    "rgb_clip": {
        "teacher": "rgb_captions",
        "source_file": MANIFEST_FILE,
        "description_column": "rgb_description",
    },

    "soil": {
        "teacher": "soil",
        "source_file": DATA_DIR / "soil_observations.csv",
        "description_column": "observation_description",
    },

    "weather": {
        "teacher": "weather",
        "source_file": DATA_DIR / "weather_observations.csv",
        "description_column": "observation_description",
    },

    "geography": {
        "teacher": "geography",
        "source_file": DATA_DIR / "geography_observations.csv",
        "description_column": "observation_description",
    },

    "crop_history": {
        "teacher": "crop_history",
        "source_file": DATA_DIR / "crop_history.csv",
        "description_column": "observation_description",
    },

    "text": {
        "teacher": "text",
        "source_file": DATA_DIR / "text_observations.csv",
        "description_column": "text_observation_description",
    },
}


# ============================================================
# 3. LOAD FIELD MANIFEST
# ============================================================

manifest = pd.read_csv(MANIFEST_FILE)

required_manifest_columns = {
    "field_id",
    "rgb_image",
    "rgb_description",
}

if not required_manifest_columns.issubset(manifest.columns):
    raise ValueError(
        "Missing required columns in field_manifest.csv: "
        f"{required_manifest_columns - set(manifest.columns)}"
    )

manifest["field_id"] = manifest["field_id"].astype(str)

field_ids = manifest["field_id"].tolist()

if manifest["field_id"].duplicated().any():
    raise ValueError("Duplicate field_id values in field_manifest.csv")

# Map image filename/stem to common field ID.
image_to_field = {}

for _, row in manifest.iterrows():
    image_name = Path(str(row["rgb_image"])).name
    image_stem = Path(image_name).stem

    image_to_field[image_name] = row["field_id"]
    image_to_field[image_stem] = row["field_id"]


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def normalize_embeddings(embeddings):
    """L2-normalize embedding vectors."""

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    return embeddings / np.clip(norms, 1e-12, None)


def resolve_field_ids(metadata, modality_name):
    """
    Resolve metadata rows to common FIELD IDs.

    Supported identifiers:
    - field_id
    - rgb_image
    - image
    - record_id containing FIELD IDs or RGB image IDs
    """

    metadata = metadata.copy()

    # Direct field ID
    if "field_id" in metadata.columns:
        ids = metadata["field_id"].astype(str)

        if ids.isin(field_ids).all():
            return ids.tolist()

    # Image filename mapping
    for column in ["rgb_image", "image"]:
        if column in metadata.columns:

            resolved = []

            for value in metadata[column].fillna("").astype(str):
                filename = Path(value).name
                stem = Path(filename).stem

                field_id = (
                    image_to_field.get(filename)
                    or image_to_field.get(stem)
                )

                resolved.append(field_id)

            if all(value is not None for value in resolved):
                return resolved

    # Record ID mapping
    if "record_id" in metadata.columns:

        resolved = []

        for value in metadata["record_id"].fillna("").astype(str):

            if value in field_ids:
                resolved.append(value)
                continue

            filename = Path(value).name
            stem = Path(filename).stem

            field_id = (
                image_to_field.get(filename)
                or image_to_field.get(stem)
            )

            resolved.append(field_id)

        if all(value is not None for value in resolved):
            return resolved

    raise ValueError(
        f"Could not map {modality_name} metadata to field IDs.\n"
        f"Available columns: {metadata.columns.tolist()}\n"
        "Check whether the metadata contains field_id, "
        "rgb_image, image, or a resolvable record_id."
    )


# ============================================================
# 5. INITIALIZE OUTPUT STORAGE
# ============================================================

# One dictionary for every field.
# Each modality will contribute exactly one retrieved description.

field_results = {
    field_id: {}
    for field_id in field_ids
}


# ============================================================
# 6. TOP-1 RETRIEVAL FOR EACH MODALITY
# ============================================================

for modality_name, config in MODALITIES.items():

    print("\n" + "=" * 65)
    print(f"PROCESSING MODALITY: {modality_name}")
    print("=" * 65)

    teacher_name = config["teacher"]

    # --------------------------------------------------------
    # Load predicted modality embeddings
    # --------------------------------------------------------

    predicted_path = (
        EMBEDDING_DIR /
        f"{modality_name}_predicted_embeddings.npy"
    )

    predicted_metadata_path = (
        EMBEDDING_DIR /
        f"{modality_name}_embedding_metadata.csv"
    )

    predicted = np.load(predicted_path).astype(np.float32)

    predicted_metadata = pd.read_csv(
        predicted_metadata_path
    )

    # --------------------------------------------------------
    # Load BGE teacher description embeddings
    # --------------------------------------------------------

    teacher_path = (
        DESCRIPTION_DIR /
        f"{teacher_name}_embeddings.npy"
    )

    teacher_metadata_path = (
        DESCRIPTION_DIR /
        f"{teacher_name}_metadata.csv"
    )

    teacher = np.load(teacher_path).astype(np.float32)

    teacher_metadata = pd.read_csv(
        teacher_metadata_path
    )

    # --------------------------------------------------------
    # Validate embedding and metadata dimensions
    # --------------------------------------------------------

    if len(predicted) != len(predicted_metadata):
        raise ValueError(
            f"{modality_name}: predicted embedding and metadata "
            "row counts do not match."
        )

    if len(teacher) != len(teacher_metadata):
        raise ValueError(
            f"{modality_name}: teacher embedding and metadata "
            "row counts do not match."
        )

    if predicted.shape[1] != teacher.shape[1]:
        raise ValueError(
            f"{modality_name}: embedding dimensions do not match. "
            f"Predicted={predicted.shape[1]}, "
            f"Teacher={teacher.shape[1]}"
        )

    # --------------------------------------------------------
    # Resolve common field IDs
    # --------------------------------------------------------

    predicted_field_ids = resolve_field_ids(
        predicted_metadata,
        modality_name + " predicted"
    )

    teacher_field_ids = resolve_field_ids(
        teacher_metadata,
        modality_name + " teacher"
    )

    # --------------------------------------------------------
    # Load original modality CSV descriptions
    # --------------------------------------------------------

    source = pd.read_csv(config["source_file"])

    description_column = config["description_column"]

    required_source_columns = {
        "field_id",
        description_column,
    }

    if not required_source_columns.issubset(source.columns):
        raise ValueError(
            f"{config['source_file'].name} is missing columns: "
            f"{required_source_columns - set(source.columns)}"
        )

    source["field_id"] = source["field_id"].astype(str)

    if source["field_id"].duplicated().any():
        raise ValueError(
            f"Duplicate field IDs in {config['source_file'].name}"
        )

    # Original descriptions indexed by field ID
    source_lookup = (
        source.set_index("field_id")[description_column]
        .fillna("")
        .astype(str)
        .to_dict()
    )

    # --------------------------------------------------------
    # Normalize embeddings
    # --------------------------------------------------------

    predicted = normalize_embeddings(predicted)
    teacher = normalize_embeddings(teacher)

    # --------------------------------------------------------
    # Cosine similarity and top-1 retrieval
    # --------------------------------------------------------

    similarity_matrix = predicted @ teacher.T

    top_indices = np.argmax(
        similarity_matrix,
        axis=1
    )

    # --------------------------------------------------------
    # Retrieve the original CSV description
    # --------------------------------------------------------

    for query_index, teacher_index in enumerate(top_indices):

        query_field_id = predicted_field_ids[query_index]

        retrieved_field_id = teacher_field_ids[teacher_index]

        if query_field_id not in field_results:
            raise ValueError(
                f"Unknown query field ID: {query_field_id}"
            )

        description = source_lookup.get(
            retrieved_field_id,
            ""
        ).strip()

        if not description:
            raise ValueError(
                f"No original description found for "
                f"{retrieved_field_id} in "
                f"{config['source_file'].name}"
            )

        # Store one top-1 description for this query field.
        field_results[query_field_id][modality_name] = description

    print(f"Query fields processed: {len(predicted_field_ids)}")
    print("Top-1 retrieval completed.")


# ============================================================
# 7. CONCATENATE ALL MODALITY DESCRIPTIONS
# ============================================================

output_data = []

for field_id in field_ids:

    descriptions = []

    for modality_name in MODALITIES:

        description = field_results[field_id].get(
            modality_name
        )

        if not description:
            raise ValueError(
                f"Missing {modality_name} description "
                f"for {field_id}"
            )

        descriptions.append(
            description.rstrip(" .")
        )

    # Join six descriptions using periods.
    combined_statistics = ". ".join(descriptions) + "."

    output_data.append({
        "field_id": field_id,
        "field_statistics": combined_statistics,
    })


# ============================================================
# 8. SAVE FINAL JSON
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output_data,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("FIELD STATISTICS GENERATION COMPLETED")
print("=" * 65)

print("Total fields:", len(output_data))
print("Total modalities:", len(MODALITIES))
print("Descriptions per field:", len(MODALITIES))
print("Output file:", OUTPUT_FILE)

# Verify the first record
print("\nFirst generated record:\n")

print(
    json.dumps(
        output_data[0],
        indent=4,
        ensure_ascii=False
    )
)

print("\nAll fields contain all six modality descriptions.")


import json
from pathlib import Path


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(r"D:\AgroLLM")

FIELD_STATS_FILE = (
    ROOT / "field_statistics" / "field_statistics.json"
)

KG_RETRIEVAL_FILE = (
    ROOT / "kg_retrieval" / "field_kg_retrieval.json"
)

OUTPUT_DIR = ROOT / "prompts"
OUTPUT_FILE = OUTPUT_DIR / "prompts.jsonl"

TOP_K = 5


# ============================================================
# 2. FIVE ANALYTICAL TASKS
# ============================================================

TASKS = {
    "field_characterization": (
        "Develop an integrated characterization of this agricultural "
        "field. Describe its important characteristics by considering "
        "the available modalities together. Use the knowledge graph "
        "evidence where relevant. Avoid unsupported assumptions."
    ),

    "soil_weather_analysis": (
        "Analyze the relationship between the field's soil and weather "
        "characteristics. Use relevant knowledge graph evidence to explain "
        "potential agricultural implications. Do not invent measurements, "
        "thresholds, or causal relationships."
    ),

    "rice_fallow_analysis": (
        "Examine the field in the context of rice-fallow agriculture. "
        "Consider crop history, soil, weather, geography, and relevant "
        "knowledge graph relationships. Identify relevant implications "
        "without assuming information that is not provided."
    ),

    "constraints_and_opportunities": (
        "Identify potential agricultural constraints and opportunities "
        "suggested by the field statistics. Use the retrieved knowledge "
        "graph evidence to support your assessment. Clearly distinguish "
        "supported observations from possible interpretations."
    ),

    "evidence_based_assessment": (
        "Produce an integrated evidence-based assessment of the field. "
        "Connect relevant field characteristics with the retrieved "
        "knowledge graph evidence. Identify evidence gaps and explain "
        "where the available information is insufficient to reach "
        "a conclusion."
    )
}


# ============================================================
# 3. COMMON INSTRUCTIONS
# ============================================================

COMMON_INSTRUCTIONS = (
    "\n\nUse the supplied field statistics and knowledge graph evidence "
    "as your primary sources. Distinguish field observations from general "
    "reference knowledge. Do not invent missing measurements, agricultural "
    "facts, or relationships. Do not provide unsupported fertilizer doses, "
    "pesticide prescriptions, irrigation thresholds, or yield predictions. "
    "If evidence is insufficient, explicitly state the limitation. "
    "The field dataset is synthetic and must not be presented as verified "
    "real-world farm measurements."
)


# ============================================================
# 4. LOAD JSON FILES
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_records(data, possible_keys):

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in possible_keys:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(
        f"Could not identify records. Expected a JSON array "
        f"or one of these keys: {possible_keys}"
    )


# ============================================================
# 5. LOAD FIELD STATISTICS
# ============================================================

def load_field_statistics():

    data = load_json(FIELD_STATS_FILE)

    records = extract_records(
        data,
        ["fields", "records", "field_statistics"]
    )

    field_stats = {}

    for record in records:

        field_id = record.get("field_id")
        statistics = record.get("field_statistics")

        if field_id is None or not statistics:
            continue

        field_stats[str(field_id)] = statistics

    if not field_stats:
        raise ValueError(
            "No valid field statistics found. "
            "Check field_statistics.json."
        )

    return field_stats


# ============================================================
# 6. LOAD KG RETRIEVAL
# ============================================================

def load_kg_retrieval():

    data = load_json(KG_RETRIEVAL_FILE)

    records = extract_records(
        data,
        ["fields", "records", "results", "retrievals"]
    )

    kg_by_field = {}

    for record in records:

        field_id = record.get("field_id")

        if field_id is None:
            continue

        # Identify the retrieved sentence list.
        results = None

        possible_keys = [
            "kg_evidence",
            "retrieved_kg",
            "retrieved_results",
            "retrieved_sentences",
            "results",
            "retrieved"
        ]

        for key in possible_keys:

            if isinstance(record.get(key), list):
                results = record[key]
                break

        if results is None:

            raise ValueError(
                f"Could not find retrieved KG sentences "
                f"for field {field_id}. Check the JSON structure."
            )

        sentences = []

        for item in results:

            if isinstance(item, str):
                sentence = item

            elif isinstance(item, dict):
                sentence = item.get("text")

            else:
                sentence = None

            if sentence and sentence.strip():
                sentences.append(sentence.strip())

            if len(sentences) == TOP_K:
                break

        kg_by_field[str(field_id)] = sentences

    if not kg_by_field:
        raise ValueError(
            "No KG retrieval records found. "
            "Check field_kg_retrieval.json."
        )

    return kg_by_field


# ============================================================
# 7. GENERATE FIVE PROMPTS PER FIELD
# ============================================================

def generate_prompts(field_stats, kg_by_field):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_prompts = 0
    skipped_fields = []

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for field_id, statistics in field_stats.items():

            if field_id not in kg_by_field:
                print(f"Skipping {field_id}: KG retrieval missing.")
                skipped_fields.append(field_id)
                continue

            kg_evidence = kg_by_field[field_id]

            if not kg_evidence:
                print(f"Skipping {field_id}: KG evidence is empty.")
                skipped_fields.append(field_id)
                continue

            for index, (task_type, instruction) in enumerate(
                TASKS.items(), start=1
            ):

                prompt_record = {
                    "prompt_id": f"{field_id}_P{index:02d}",
                    "field_id": field_id,
                    "task_type": task_type,
                    "field_statistics": statistics,
                    "kg_evidence": kg_evidence,
                    "prompt": instruction + COMMON_INSTRUCTIONS
                }

                file.write(
                    json.dumps(
                        prompt_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_prompts += 1

    # ========================================================
    # 8. GENERATION SUMMARY
    # ========================================================

    print("\n" + "=" * 50)
    print("PROMPT GENERATION COMPLETED")
    print("=" * 50)

    print(f"Fields with statistics : {len(field_stats)}")
    print(f"Fields with KG retrieval: {len(kg_by_field)}")
    print(f"Skipped fields         : {len(skipped_fields)}")
    print(f"Prompts generated      : {total_prompts}")
    print(f"Prompts per field      : {len(TASKS)}")

    print(f"\nOutput file: {OUTPUT_FILE}")

    if skipped_fields:
        print("\nSkipped field IDs:")
        print(skipped_fields)


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    print("Loading field statistics...")
    field_stats = load_field_statistics()

    print("Loading KG retrieval...")
    kg_by_field = load_kg_retrieval()

    print("Generating prompts...")
    generate_prompts(field_stats, kg_by_field)

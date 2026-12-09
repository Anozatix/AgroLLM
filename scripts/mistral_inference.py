
import json
import time
from pathlib import Path

import ollama


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\AgroLLM")

INPUT_FILE = ROOT / "prompts" / "prompts.jsonl"

OUTPUT_DIR = ROOT / "mistral_outputs"

# Final output: standard JSON array
OUTPUT_FILE = OUTPUT_DIR / "mistral_responses.json"

# Intermediate checkpoint: one JSON object per line
CHECKPOINT_FILE = OUTPUT_DIR / "inference_checkpoint.jsonl"

MODEL_NAME = "mistral:7b-instruct"

TEMPERATURE = 0.2

# Delay between consecutive requests (seconds)
REQUEST_DELAY = 0.5


# ============================================================
# 2. SYSTEM INSTRUCTION
# ============================================================

SYSTEM_PROMPT = """
You are an agricultural research assistant working on
rice-fallow decision intelligence.

Analyze the supplied field statistics and knowledge graph evidence
carefully.

Distinguish field observations from general reference knowledge.

Do not invent missing measurements, agricultural facts,
or relationships.

Do not provide unsupported fertilizer doses, pesticide prescriptions,
irrigation thresholds, or yield predictions.

If evidence is insufficient, explicitly state the limitation.

The field dataset is synthetic and must not be presented as
verified real-world farm measurements.

Provide a clear, structured, evidence-grounded analytical response.
"""


# ============================================================
# 3. LOAD PROMPTS
# ============================================================

def load_prompts():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {INPUT_FILE}"
        )

    prompts = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                prompts.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    if not prompts:
        raise ValueError("No prompts found in prompts.jsonl")

    return prompts


# ============================================================
# 4. LOAD CHECKPOINT
# ============================================================

def load_checkpoint():

    results = {}

    if not CHECKPOINT_FILE.exists():
        return results

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)
                prompt_id = record.get("prompt_id")

                if prompt_id:
                    # Latest checkpoint entry takes precedence.
                    results[prompt_id] = record

            except json.JSONDecodeError:
                continue

    return results


# ============================================================
# 5. SAVE CHECKPOINT
# ============================================================

def save_checkpoint_record(record):

    with open(
        CHECKPOINT_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# ============================================================
# 6. PREPARE MISTRAL INPUT
# ============================================================

def prepare_user_message(record):

    field_statistics = record["field_statistics"]

    kg_evidence = record["kg_evidence"]

    task_instruction = record["prompt"]

    kg_text = "\n".join(
        f"- {sentence}" for sentence in kg_evidence
    )

    user_message = f"""
FIELD ID:
{record['field_id']}

FIELD STATISTICS:
{field_statistics}

RETRIEVED KNOWLEDGE GRAPH EVIDENCE:
{kg_text}

ANALYTICAL TASK:
{task_instruction}

Provide your analysis based on the supplied information.
"""

    return user_message


# ============================================================
# 7. RUN SINGLE INFERENCE
# ============================================================

def run_inference(record):

    user_message = prepare_user_message(record)

    response = ollama.chat(
        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            }
        ],

        options={
            "temperature": TEMPERATURE
        },

        stream=False
    )

    # Extract generated response
    generated_text = response.message.content

    return generated_text


# ============================================================
# 8. MAIN INFERENCE PIPELINE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("AGRIXAI - MISTRAL INFERENCE")
    print("=" * 55)

    print("\nLoading prompts...")

    prompts = load_prompts()

    print(f"Total prompts: {len(prompts)}")

    print("\nLoading previous checkpoint...")

    results = load_checkpoint()

    successful_ids = {
        prompt_id
        for prompt_id, record in results.items()
        if record.get("status") == "success"
    }

    print(f"Previously completed: {len(successful_ids)}")

    pending = [
        record for record in prompts
        if record["prompt_id"] not in successful_ids
    ]

    print(f"Remaining prompts: {len(pending)}")

    if not pending:
        print("\nAll prompts have already been processed.")

    # ========================================================
    # PROCESS PROMPTS ONE BY ONE
    # ========================================================

    for index, record in enumerate(pending, start=1):

        prompt_id = record["prompt_id"]

        print("\n" + "-" * 55)
        print(f"Processing {index}/{len(pending)}")
        print(f"Prompt ID: {prompt_id}")
        print(f"Field ID: {record['field_id']}")
        print(f"Task: {record['task_type']}")

        try:

            generated_text = run_inference(record)

            output_record = {
                "prompt_id": prompt_id,
                "field_id": record["field_id"],
                "task_type": record["task_type"],
                "status": "success",
                "response": generated_text
            }

            print("\nMistral response:")
            print(generated_text)

        except Exception as error:

            output_record = {
                "prompt_id": prompt_id,
                "field_id": record.get("field_id"),
                "task_type": record.get("task_type"),
                "status": "error",
                "error": str(error)
            }

            print(f"\nInference failed: {error}")

        # Update in-memory results
        results[prompt_id] = output_record

        # Save every result immediately
        save_checkpoint_record(output_record)

        # Update final JSON after every inference
        save_final_json(results)

        time.sleep(REQUEST_DELAY)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    successful = sum(
        1 for record in results.values()
        if record.get("status") == "success"
    )

    failed = sum(
        1 for record in results.values()
        if record.get("status") == "error"
    )

    print("\n" + "=" * 55)
    print("INFERENCE COMPLETED")
    print("=" * 55)

    print(f"Total prompts       : {len(prompts)}")
    print(f"Successful responses: {successful}")
    print(f"Failed responses    : {failed}")
    print(f"Final JSON          : {OUTPUT_FILE}")
    print(f"Checkpoint          : {CHECKPOINT_FILE}")


# ============================================================
# 9. SAVE FINAL JSON
# ============================================================

def save_final_json(results):

    ordered_results = list(results.values())

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:

        json.dump(
            ordered_results,
            file,
            ensure_ascii=False,
            indent=2
        )

    temp_file.replace(OUTPUT_FILE)


# ============================================================
# 10. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()

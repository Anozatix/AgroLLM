
import json
import pandas as pd
from bert_score import score
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "mistral_outputs"

CANDIDATE_FILE = OUTPUT_DIR / "mistral_responses.json"
REFERENCE_FILE = OUTPUT_DIR / "reference_responses.json"

OUTPUT_CSV = OUTPUT_DIR / "bert_score_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "bert_score_results.json"

# --------------------------------------------------
# LOAD JSON FILES
# --------------------------------------------------

with open(CANDIDATE_FILE, "r", encoding="utf-8") as f:
    candidates = json.load(f)

with open(REFERENCE_FILE, "r", encoding="utf-8") as f:
    references = json.load(f)

# --------------------------------------------------
# MATCH RESPONSES USING prompt_id
# --------------------------------------------------

reference_map = {
    item["prompt_id"]: item for item in references
}

matched_data = []

for candidate in candidates:

    prompt_id = candidate["prompt_id"]

    if prompt_id not in reference_map:
        print(f"Skipping unmatched prompt: {prompt_id}")
        continue

    reference = reference_map[prompt_id]

    if candidate.get("status") != "success":
        continue

    if reference.get("status") != "success":
        continue

    candidate_text = candidate.get("response", "").strip()
    reference_text = reference.get("response", "").strip()

    if not candidate_text or not reference_text:
        continue

    matched_data.append({
        "prompt_id": prompt_id,
        "field_id": candidate["field_id"],
        "task_type": candidate["task_type"],
        "candidate": candidate_text,
        "reference": reference_text
    })

print(f"Matched responses: {len(matched_data)}")

if not matched_data:
    raise ValueError("No matching successful responses found.")

# --------------------------------------------------
# CALCULATE BERTSCORE
# --------------------------------------------------

candidate_texts = [x["candidate"] for x in matched_data]
reference_texts = [x["reference"] for x in matched_data]

P, R, F1 = score(
    candidate_texts,
    reference_texts,
    lang="en",
    model_type="roberta-large",
    batch_size=8,
    verbose=True,
    rescale_with_baseline=True
)

# --------------------------------------------------
# INDIVIDUAL RESULTS
# --------------------------------------------------

results = []

for i, item in enumerate(matched_data):

    results.append({
        "prompt_id": item["prompt_id"],
        "field_id": item["field_id"],
        "task_type": item["task_type"],
        "bert_precision": round(P[i].item(), 4),
        "bert_recall": round(R[i].item(), 4),
        "bert_f1": round(F1[i].item(), 4)
    })

df = pd.DataFrame(results)

# Save individual scores
df.to_csv(OUTPUT_CSV, index=False)

# --------------------------------------------------
# OVERALL SCORES
# --------------------------------------------------

overall = {
    "precision": round(df["bert_precision"].mean(), 4),
    "recall": round(df["bert_recall"].mean(), 4),
    "f1": round(df["bert_f1"].mean(), 4),
    "total_responses": len(df)
}

# --------------------------------------------------
# TASK-WISE SCORES
# --------------------------------------------------

task_summary = (
    df.groupby("task_type")[
        ["bert_precision", "bert_recall", "bert_f1"]
    ]
    .mean()
    .round(4)
    .reset_index()
    .to_dict(orient="records")
)

# --------------------------------------------------
# SAVE FINAL JSON
# --------------------------------------------------

final_output = {
    "overall": overall,
    "task_wise": task_summary,
    "individual_results": results
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(final_output, f, indent=4, ensure_ascii=False)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========== OVERALL BERTSCORE ==========")
print(f"Precision : {overall['precision']}")
print(f"Recall    : {overall['recall']}")
print(f"F1        : {overall['f1']}")
print(f"Responses : {overall['total_responses']}")

print("\n========== TASK-WISE BERTSCORE ==========")
print(pd.DataFrame(task_summary).to_string(index=False))

print("\nResults saved inside:", OUTPUT_DIR)
print("CSV :", OUTPUT_CSV)
print("JSON:", OUTPUT_JSON)

# AgriXAI--RiceFallow

**Multimodal, Knowledge-Grounded and Explainable AI for
Climate-Resilient Rice--Fallow Decision Intelligence in Odisha**

AgriXAI--RiceFallow is a research prototype exploring how heterogeneous
field observations and agricultural reference knowledge can be combined
to support evidence-grounded analysis of rice and rice--fallow systems.
The pipeline links multimodal field representations with a
sentence-based Knowledge Graph (KG), retrieves relevant evidence, and
uses a language model to generate structured field analyses.

> **Research-prototype notice:** The current field dataset is synthetic.
> It is intended for pipeline development, schema testing, retrieval
> experiments and prototype demonstrations. It is not a collection of
> verified field measurements and must not be used to make real
> agronomic recommendations or scientific performance claims.

## 1. Research motivation

Post-rice cropping decisions depend on more than the visible crop in an
image. Relevant context can include soil properties, residual moisture,
recent weather, terrain, crop stage, previous land use and management
history, together with agronomic knowledge.

The project investigates two connected problems:

1.  **Multimodal field representation:** represent a field using
    available imagery, structured observations and text, including cases
    where modalities are missing.
2.  **Knowledge-grounded analysis:** retrieve relevant agricultural
    reference knowledge and use it alongside field descriptions to
    produce cautious, explainable analyses.

The longer-term research direction includes field-state estimation,
evidence-aware crop alternatives, uncertainty communication and decision
support. These broader capabilities are research objectives unless
explicitly identified below as implemented.

## 2. Current prototype scope

The current working pipeline uses six available modalities:

  -----------------------------------------------------------------------
  Modality                            Prototype input
  ----------------------------------- -----------------------------------
  RGB                                 Field image and natural-language
                                      caption

  Soil                                Soil properties and
                                      natural-language description

  Weather                             Field-level weather summary and
                                      description

  Geography                           Terrain and location attributes
                                      with a description

  Crop history                        Current crop/stage context and
                                      previous crop or land-use history

  Text                                Field notes and contextual
                                      descriptions
  -----------------------------------------------------------------------

**Multispectral imagery is not included in the current
dataset/pipeline.** It may be part of the wider research design, but
should not be presented as an active input to this current experiment.

### Dataset characteristics

-   60 linked synthetic field records, identified as
    `FIELD0001`--`FIELD0060`.
-   Corresponding RGB records/images identified as `RGB0001`--`RGB0060`.
-   Modality records are linked through field identifiers.
-   Weather observations are field-level summaries, including 7-day and
    30-day rainfall summaries; they are not daily time-series
    measurements.
-   Geography coordinates are simulated placeholders.
-   Non-RGB values, histories and field notes are synthetic.

The modality tables include natural-language descriptions so structured
observations can be represented in a common text-embedding space.

## 3. Representation and embedding pipeline

The current embedding design uses BGE text embeddings as the shared
target representation.

### Text encoder

-   Model: `BAAI/bge-base-en-v1.5`
-   Embedding dimension: 768
-   Text descriptions are encoded directly into the shared
    768-dimensional space.

### RGB branch

-   Visual encoder: frozen OpenAI CLIP `ViT-B/32`
-   A trainable projection MLP maps the CLIP image representation (512
    dimensions) to the 768-dimensional BGE space.

### Structured modality branches

Soil, weather, geography and crop-history inputs are processed by
modality-specific MLP encoders. Their outputs are mapped to 768
dimensions to align with corresponding BGE description embeddings.

### Alignment objective

The current alignment experiment uses cosine alignment between each
modality's predicted embedding and its corresponding BGE description
embedding. It does **not** use a contrastive, cross-modal or
consensus-contrastive objective in this current version.

The purpose is to place modality representations into a common semantic
space so a predicted field-modality embedding can be compared with a
corpus of natural-language descriptions.

## 4. Field statistics construction

For each available modality:

1.  Compare the query field's predicted modality embedding against the
    corresponding BGE description-embedding corpus using cosine
    similarity.
2.  Retrieve exactly the top-1 description.
3.  Fetch the original description text from the source modality CSV.
4.  Combine the selected descriptions into one field-level text string,
    separated by `.`.

The resulting JSON contains one record per query field with only: -
`field_id` - `field_statistics`

The selected description may have originated from a different synthetic
field because retrieval is semantic rather than a strict same-field
lookup. Top-1 retrieval can therefore introduce cross-field attribution
errors. Retrieved text should be treated as selected semantic evidence,
not automatically as a verified observation of the query field.

## 5. Knowledge Graph and evidence retrieval

The agricultural reference corpus is stored in `kg_sentence_corpus.csv`.
It contains natural-language sentences representing KG nodes and
relationships.

The corpus covers concepts such as: - Rice, pulse and oilseed crops. -
Rice-fallow and rice-pulse cropping systems. - Kharif and rabi
seasons. - Rice growth stages. - Soil, water, weather and
field-management concepts. - Relationships among crops, stages,
conditions, risks and practices.

The sentence records preserve graph-related fields such as sentence and
record identifiers, node or edge type, source and target nodes,
relation, source identifiers and evidence status. This supports dense
semantic retrieval while retaining provenance information in the source
data.

### Current retrieval flow

1.  Encode KG sentence text using `BAAI/bge-base-en-v1.5`.
2.  Represent the field query in the same embedding space.
3.  Retrieve the top-5 KG sentences by cosine similarity for each field.
4.  Pass the retrieved sentence text to the language model as reference
    evidence.

The current prompt input uses retrieved KG evidence as plain text
sentences. The original KG corpus retains identifiers and evidence
metadata; those fields are not included in the simplified language-model
evidence list.

**Dense sentence retrieval is not full graph traversal or graph
reasoning.** Explicit graph expansion, relation-constrained retrieval
and hybrid lexical/semantic/graph ranking are potential extensions, not
assumptions about the current retrieval stage.

## 6. Prompt generation and language-model analysis

Five separate analytical prompts are created per field:

  -----------------------------------------------------------------------
  Task type                           Purpose
  ----------------------------------- -----------------------------------
  `field_characterization`            Summarise field context from the
                                      supplied field statistics.

  `soil_weather_analysis`             Analyse supplied soil and weather
                                      context cautiously.

  `rice_fallow_analysis`              Discuss the rice--fallow context
                                      using field information and
                                      reference evidence.

  `constraints_and_opportunities`     Identify relevant considerations,
                                      constraints and possible
                                      opportunities without asserting
                                      unsupported suitability.

  `evidence_based_assessment`         Integrate field descriptions and KG
                                      evidence while identifying evidence
                                      gaps and uncertainty.
  -----------------------------------------------------------------------

Each JSONL prompt record contains: - `prompt_id` - `field_id` -
`task_type` - `field_statistics` - `kg_evidence` - `prompt`

Prompt instructions require the model to distinguish supplied field
information from general reference knowledge, avoid inventing
measurements or relationships, identify evidence gaps and avoid
unsupported fertilizer/pesticide doses, irrigation thresholds, diagnoses
or yield predictions.

### Mistral inference

-   Local inference runtime: Ollama
-   Model: `mistral:7b-instruct`
-   Each prompt is sent as an independent model request.
-   Responses are saved with prompt and field identifiers.
-   Checkpointing supports continuation after an interrupted run.

The current evaluation subset contains **100 successful responses**
covering `FIELD0001`--`FIELD0020`, with five task types per field. This
is a subset of the 60-field synthetic prototype.

## 7. Evaluation with BERTScore

Generated Mistral responses are compared with reference summaries
created from the corresponding field-level source data. The reference
file follows the same record structure and is matched to model outputs
by `prompt_id`.

The evaluation calculates: - BERTScore Precision - BERTScore Recall -
BERTScore F1 - Overall averages - Task-wise averages - Per-prompt scores

The evaluation script is located in the project root, outside
`mistral_output`, and reads/writes files inside that folder.

``` text
AgroLLM/
├── calculate_bert_score.py
└── mistral_output/
    ├── mistral_responses.json
    ├── reference_responses.json
    ├── bert_score_results.csv
    └── bert_score_results.json
```

Install dependencies:

``` bash
pip install bert-score pandas
```

Run from the project root:

``` bash
python calculate_bert_score.py
```

If `roberta-large` is used as the BERTScore backbone, the first run may
need to download the model.

### Interpreting the metric

The reference summaries are programmatically constructed from synthetic
field data. They are not expert-annotated ground truth. BERTScore
therefore measures semantic similarity to these reference summaries; it
does not establish factual correctness, evidence attribution, agronomic
validity or real-world decision quality.

For stronger evaluation, report task-wise scores and separately check: -
Whether statements are supported by the correct field's source
records. - Whether retrieved KG evidence is represented accurately. -
Whether the response invents field attributes or causal explanations. -
Whether uncertainty and missing information are communicated
appropriately. - Whether recommendations exceed what the available
evidence supports.

## 8. Data and artifact organisation

The project has used a directory structure similar to the following.
Adapt folder names to the actual local checkout if they differ.

``` text
AgroLLM/
├── data/
│   ├── modalities/
│   │   ├── soil_observations.csv
│   │   ├── weather_observations.csv
│   │   ├── geography_observations.csv
│   │   ├── crop_history.csv
│   │   ├── text_observations.csv
│   │   ├── field_manifest.csv
│   │   └── field_master.csv
│   ├── rgb/
│   │   └── ... RGB field images ...
│   └── knowledge_graph/
│       └── kg_sentence_corpus.csv
├── description_embeddings/
├── modality_embeddings/
├── field_statistics/
│   └── field_statistics.json
├── kg_retrieval/
│   └── field_kg_retrieval.json
├── prompts/
│   └── prompts.jsonl
├── mistral_output/
│   ├── mistral_responses.json
│   ├── inference_checkpoint.jsonl
│   ├── reference_responses.json
│   ├── bert_score_results.csv
│   └── bert_score_results.json
├── calculate_bert_score.py
└── README.md
```

This is a logical overview, not a guarantee that every intermediate
directory or artifact is present in every project copy.

## 9. Reproducibility and evidence boundaries

Keep these distinctions explicit when running experiments or reporting
results:

-   **Synthetic field data:** simulated inputs for development and
    demonstration.
-   **Field statistics:** descriptions selected by semantic top-1
    retrieval; not necessarily all sourced from the same field ID.
-   **KG evidence:** general reference-knowledge sentences retrieved for
    a field query; not direct measurements of that field.
-   **Mistral response:** generated analysis conditioned on supplied
    field statistics and KG sentences.
-   **Reference response:** a programmatically prepared comparison
    summary based on source records; not an expert gold label.
-   **BERTScore:** text similarity metric; not a factuality or
    agronomic-validity metric.

Do not interpret simulated coordinates as real locations, synthetic
measurements as sensor observations, or general KG statements as proof
that a condition is present in a particular field.

## 10. Limitations

1.  The current dataset is synthetic and small.
2.  Weather is represented as a field-level summary rather than a daily
    time series.
3.  Geography coordinates are simulated placeholders.
4.  Semantic top-1 description retrieval can select text associated with
    another field.
5.  Top-5 dense KG retrieval may return relevant sentences without
    performing explicit graph traversal.
6.  Language-model outputs can overgeneralise, infer unsupported
    properties or misattribute retrieved descriptions.
7.  BERTScore against generated references does not independently verify
    factual correctness.
8.  The prototype does not establish validated crop suitability, yield,
    irrigation requirements, pest/disease diagnosis or field-level
    recommendations.

## 11. Suggested next research steps

-   Add provenance-aware retrieval so every selected description can be
    traced to its source field and modality.
-   Evaluate strict field-linked retrieval against semantic top-1
    retrieval to quantify cross-field contamination.
-   Add retrieval diagnostics and inspect top-k similarity results.
-   Separate field observations from general KG evidence in the prompt
    and generated output schema.
-   Evaluate factual grounding and field attribution in addition to
    BERTScore.
-   Replace synthetic inputs with real, spatially and temporally aligned
    field observations when available.
-   Validate agronomic decision logic with domain experts and suitable
    local evidence before presenting it as a recommendation.
-   Extend from sentence retrieval to explicit graph-aware retrieval and
    evidence-linked explanations as a separately evaluated module.

------------------------------------------------------------------------

## Acknowledgement

**Project:** AgriXAI--RiceFallow\
**Researcher:** Prithvijit Das\
**Programme:** M.Tech Data Science, Tezpur University\
**Research guide:** Tribikram Pradhan

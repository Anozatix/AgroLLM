# AgriXAI–RiceFallow Knowledge Graph (KG) v1

## Purpose
A sentence-augmented, structured reference KG for rice production and rice-fallow decision intelligence, with an Odisha/eastern-India emphasis. It supports semantic retrieval over node and edge sentences, graph traversal, and evidence-aware explanation.

## Package contents
- `nodes.csv`: entity/concept registry; one row per node.
- `edges.csv`: directed typed relationships; one row per edge with a natural-language sentence.
- `kg_sentence_corpus.csv`: embedding-ready corpus containing one sentence per node or edge, retaining graph identifiers.
- `sources.csv`: source registry and URLs.
- `predicate_dictionary.csv`: relation vocabulary and short descriptions.
- `kg_schema.json`: machine-readable schema and constraints.

## Core representation
Every edge is represented as `(source_node, relation, target_node)` and also stores:
- `edge_sentence`: natural-language verbalization;
- `evidence_status`: source-supported general knowledge, methodological constraint, or ontology/conceptual relation;
- `source_ids`: IDs in `sources.csv`;
- `qualifier`: scope, caveat, or interpretation constraint;
- `confidence` and `applicability`.

## Retrieval
1. Embed `kg_sentence_corpus.csv:text`.
2. Retrieve top-k node and edge sentences for a field description.
3. Resolve each result to `record_id`.
4. For an edge result, load its source and target nodes.
5. Expand one or two graph hops only after relevance and evidence filtering.
6. Return the sentences with provenance and qualifiers to the explanation layer.

Do not discard triple structure after embedding. Sentence similarity finds relevant statements; graph traversal supplies explicit connectivity.

## Scope and limitations
- This is a curated prototype reference KG, not a complete agronomic ontology or field-specific expert system.
- Relationships are general and context-dependent, not universal prescriptions.
- No fixed fertilizer dose, pesticide dose, disease diagnosis, irrigation threshold, or yield prediction is encoded.
- RGB imagery cannot independently establish soil pH, soil nutrient status, salinity, or the cause of visible crop stress.
- The companion 60-field dataset contains synthetic soil, weather, terrain, crop-history, and text values. Keep these labelled `synthetic_prototype`; they are not measured observations.
- Do not connect synthetic values to reference-knowledge edges as if they were verified facts about actual farms. Store field instances/observations in a separate layer with provenance, date, method, spatial resolution, and status.

## Source interpretation
Sources are institutional and research resources used to ground broad concepts. Some edges are conceptual ontology relations or methodological constraints rather than direct quotations from one source. Consult `evidence_status`, `source_ids`, and `qualifier` for each edge.

## Recommended next step
Create a separate field-observation graph layer that links each `FIELDxxxx` record to its observed or simulated attributes. Keep it separate from the domain KG so synthetic prototypes cannot silently become agronomic ground truth.

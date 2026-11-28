# Manual claim/evidence labeling protocol

The manual set is a future annotation task, not model-generated training data. No examples have been collected or labeled for this milestone. The target is approximately 150 reviewed examples if qualified human annotators are available.

1. Sample claims and passages from papers that are not already used in SciFact, and record the exact source URL and passage. Use a paper-level sampling register so all excerpts from one paper stay in one split.
2. Two annotators independently label each pair using only the claim and exact passage. Do not expose model predictions during first-pass labeling.
3. `Supported`: the passage directly entails the complete claim. `Contradicted`: it states an incompatible finding. `Insufficient evidence`: it is silent, ambiguous, or only partially addresses the claim. This three-way rubric intentionally has no partial-support label.
4. Each annotator records a short rationale. A third reviewer adjudicates disagreements and fills `reviewer_id`; only `review_status=adjudicated` rows are eligible for training or evaluation.
5. Store rows as JSONL conforming to `manual_annotation.schema.json`, retain the sampling/consent and provenance log privately, and never infer a label from a model prediction.
6. Group by paper and near-duplicate claim before assigning manual train/validation/test partitions. Do not put examples from one paper in multiple partitions or tune on the held-out test partition.

Place private annotations under `backend/ml/data/manual/` (Git-ignored). The blank schema is committed; no placeholder examples are included.

# Annotation rubric (all 3 annotators label independently, then resolve disputes together)

For each pair (A, B) judge **how much of the teachable content overlaps**, ignoring wording, level labels and course codes.

| Label | Meaning | Rule of thumb |
|---|---|---|
| **Low** | Different courses | ≤ 1 unit-level topic in common; only generic foundations shared |
| **Medium** | Partial overlap | 2–3 units cover the same topics, or the same topics at clearly different depth |
| **High** | Substantial overlap / near duplicate | ≥ 4 units (or ≳ 50% of content) cover the same topics at similar depth |

Edge cases: same topic but undergraduate vs postgraduate depth → **Medium**. Same textbook only → does not count. Cross-department
pairs are judged on content, not department. Record doubts in a `notes` column. The sheet's first 120 rows are shared by all three
annotators; `make aggregate` reports Fleiss' κ and pairwise Cohen's κ. Target κ ≥ 0.6; if lower, refine this rubric and relabel the shared rows.
Optionally also rate **novelty** (0–1) of ~50 courses in `data/processed/novelty_ratings.csv` (`course_id,rating`) to validate the novelty score.

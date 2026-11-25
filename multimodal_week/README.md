# Matched multimodal validation, November 2026

Read [the review and reproduction guide](../Team_Review/multimodal/matched_text_20261125/README.md).

This independent package evaluates the unchanged multimodal heads on the text team's
exact saved corruptions. It can be added to main without importing the unrelated
`multimodal_yi` branch history. It does not import the legacy `src` package.

Entry points: `evaluate`, `analyze`, `figures`, `cases`, `publish` and `test_integrity`.
`snapshot` is a maintainer provenance-capture tool; normal users use the committed inputs.
The name `publish` means **prepare local Git evidence**; it performs no remote action.

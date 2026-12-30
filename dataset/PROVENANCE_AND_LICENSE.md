# EviGuard Phase II — Dataset Provenance, Consent & License Registry

## Evidence status

The project owner reports that the internal pilot material was staged by team
members with consent and that no external personal data was collected. The
repository does not contain consent forms, facility permission, ethics
review/exemption, or an audit record that verifies those claims. Treat them as
owner-reported, not independently verified, until the records below are
provided. Do not include identifiable consent documents in this repository.

The public-media log records 15 Unsplash images and three Pexels video clips.
The source descriptions include people and/or hands in some public media;
therefore a blanket claim of "zero external PII" is not substantiated by this
repository. No names or contact details are recorded in the dataset metadata,
but that is not equivalent to a visual-identity review. Confirm the applicable
license terms and suitability for the intended research/publication before
redistribution.

## Dataset versions and scope

| Version | Date | Unique images | Train / val / test | Provenance |
|---|---|---:|---|---|
| `v1.0-phase1` | 2026-12-07 | 287 | 201 / 43 / 43 | Existing internal academic corpus; consent and capture records are not archived in this repository. |
| `v2.0-phase2` | 2026-12-29 | 302 | 212 / 45 / 45 | 287-image legacy corpus plus 15 public distractor images; manifest digest `f9da0acc005f`. Three public Pexels clips are in `dataset/raw_staged/videos` and are not part of the 302-image split. See `split_manifest_v2.json` and `PROVENANCE_LOG_TEMPLATE.csv`. |

Target classes remain those in `data.yaml`: `exam_chit`, `cell_phone`, and
`book`. Public physical-distractor images are logged as negative examples.
Lighting and occlusion variants in the evaluation are synthetic transforms,
not additional captured images.

## Records required before claiming ethics/provenance completion

Fill these from actual records; if an item is not applicable, record the
documented rationale rather than leaving an implied approval:

- Institution and facility/premises covered, and the responsible authority.
- Written permission/approval reference, issue date, and validity period.
- Ethics committee / IRB review or formal exemption reference.
- Consent form version/date and pseudonymous participant reference(s).
- Data controller, authorized storage location, retention period, and deletion
  procedure.
- Reviewer sign-off/date for the capture setting and bystander review.
- Per-asset license/source verification and a review of human imagery.

The CSV marks the legacy corpus consent and personal-data status as
owner-reported and unverified. Rows marked `NOT CAPTURED` describe abandoned
capture plans and are not dataset assets. Public-media attribution does not
substitute for institutional permission or participant consent.

## Provenance log

`PROVENANCE_LOG_TEMPLATE.csv` records the source IDs, split/use, public source
URLs, and current verification limits. Copy it to a separate provenance log
when appending future source batches; do not overwrite existing source records.

# Data tiers

- `raw/`: original outputs, write-once; sha256 in `raw/MANIFEST.json` (`src/raw_ingest.py` refuses to overwrite).
- `validated/`: derived from raw by `src/validate_forensics.py` (statistics, intervals, failure cases).
- `paper_ready/`: copied here only when `src/audit_validated.py` recomputes every value from raw with separate code and finds no mismatch, or when Sen confirms. **The paper may only quote this directory.**

The audit catches arithmetic and transcription errors; it does not judge whether an experiment measures the right thing.
`validated/blind2_audit` predates the tiers and is not in paper_ready.

# Lalonde data

This CSV is preserved byte-for-byte from the source in `lalonde_provenance.json`.
The loader verifies its SHA-256 and sample counts before returning a Study.

Treatment: `treat`. Outcome: `re78`. Covariates: `age`, `educ`, `race`,
`married`, `nodegree`, `re74`, `re75`. `rownames` is renamed to `unit_id` by
the loader. No rows or monetary amounts are transformed.

This is an observational NSW/PSID comparison, not the original randomized
control group. No true ATE is known for this combined sample.

The dataset is distributed with MatchIt (GPL >=2); see `GPL-2.0.txt` and
the project-level `THIRD_PARTY_NOTICES.md`. It is not part of the original
MIT-licensed synthetic data or code.

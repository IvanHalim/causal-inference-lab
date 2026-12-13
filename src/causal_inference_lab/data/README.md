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

## Hillstrom randomized email experiment

Kevin Hillstrom released this three-arm retail experiment in March 2008. On December 6, 2026 the lab verified the compressed scikit-uplift release (upstream MD5 `a68a81291f53a14f4e29002629803ba3`). The SHA-256 values for the original archive and the bundled six-cell summary are in `hillstrom_provenance.json`. The archive has 64,000 individual records. The package includes our computed group counts and outcome moments in `hillstrom_moments.csv`. [Author's assignment description and dictionary](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Pinned data release](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1)

`python scripts/prepare_hillstrom.py --download --out outputs/hillstrom` retrieves and verifies the archive in memory. With an existing compressed file use `--raw path/to/hillstorm_no_indices.csv.gz` in place of `--download`. The script reproduces both bundled files and `row_analysis.json`, compares the unadjusted row and aggregate estimates, fits cross-fitted AIPW, reports baseline balance, and runs a three-way held-out policy comparison. For that comparison only, contribution is 40% of actual spend less $0.10 per assigned email. The new-customer comparator uses baseline tenure. The output carries pointwise sampling intervals and the paired learned-minus-predefined contrast. The original data and raw-row regression are optional for the CLI, dashboard and notebooks.

The sample comprises 21,307 men's merchandise email, 21,387 women's merchandise email and 21,306 no email assignments. The primary comparison excludes the female-merchandise *assignment arm*. Customer gender is unavailable. New-customer status is measured before assignment. Outcomes are two-week dollars, conversion and visit. Each cell's moments sum across customers, with separate sums of squares for reconstructing unbiased within-arm variances. No source rows are redistributed.

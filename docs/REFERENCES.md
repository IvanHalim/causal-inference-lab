# References and provenance

Implementation and explanations are original. Mathematical definitions were checked against primary author/package resources. These links are optional reading; running the project does not fetch them.

- Hernán, M. A., and Robins, J. M. (2020). *Causal Inference: What If*. [Author's book page](https://miguelhernan.org/whatifbook). Identification, potential outcomes, standardization, weighting, and selection bias.
- Chernozhukov et al. (2018). Double/debiased machine learning for treatment and structural parameters. [DOI](https://doi.org/10.1111/ectj.12097). Orthogonal scores and sample splitting.
- DoubleML authors. [Score functions](https://docs.doubleml.org/stable/guide/scores.html) and [cross-fitting](https://docs.doubleml.org/stable/guide/resampling.html). The lab implements its own small AIPW routine; it does not depend on or claim feature parity with DoubleML.
- Callaway, B., and Sant'Anna, P. H. C. (2021). Difference-in-Differences with Multiple Time Periods. [Author package guide](https://bcallaway11.github.io/did/articles/multi-period-did.html). Used to delineate why this lab restricts its DiD implementation to common adoption.
- Calonico, Cattaneo, Farrell, and Titiunik / rdrobust maintainers. [rdrobust](https://github.com/rdpackages/rdrobust). Further reading for inference beyond the lab's simple fixed-bandwidth local-linear RDD.
- Ho, Imai, King, Stuart, and Greifer / MatchIt maintainers. [Lalonde data documentation](https://kosukeimai.github.io/MatchIt/reference/lalonde.html). Describes the 614-row NSW/PSID sample and its variables.
- LaLonde, R. J. (1986). Evaluating the Econometric Evaluations of Training Programs with Experimental Data. *American Economic Review*, 76, 604–620.
- Dehejia, R. H., and Wahba, S. (1999). Causal Effects in Nonexperimental Studies: Reevaluating the Evaluation of Training Programs. *JASA*, 94, 1053–1062.
- [Rdatasets CSV mirror](https://vincentarelbundock.github.io/Rdatasets/csv/MatchIt/lalonde.csv), retrieved 2026-12-02. The precise downloaded bytes are checksummed and bundled for offline reproducibility. [MatchIt license declaration](https://github.com/kosukeimai/MatchIt/blob/master/DESCRIPTION).

No book text or external source code is bundled. The third-party dataset is described separately in `THIRD_PARTY_NOTICES.md`.

- Kevin Hillstrom (2008). Assignment fractions, marketing treatments, recorded variables, recent-customer eligibility and the two-week follow-up for the retail study. [Original experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
- Scikit-uplift maintains a compressed mirror with a published integrity check. The archive SHA-256 and aggregate reconstruction are recorded alongside the package data. [Release](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1) · [Loader](https://www.uplift-modeling.com/en/latest/_modules/sklift/datasets/datasets.html)

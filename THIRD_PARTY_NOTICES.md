# Third-party notices

## Lalonde NSW/PSID data

`src/causal_inference_lab/data/lalonde.csv` is the MatchIt package's Lalonde
dataset, distributed through the Rdatasets mirror. It is reproduced unchanged
from the recorded CSV URL. MatchIt is distributed under GPL version 2 or later;
the bundled dataset retains its source terms and is not relicensed as MIT.
The GPL v2 text accompanies the data as `GPL-2.0.txt`.

Source package authors/maintainers: Daniel Ho, Kosuke Imai, Gary King,
Elizabeth Stuart, Noah Greifer, and contributors. Original studies: Robert
LaLonde (1986); Rajeev Dehejia and Sadek Wahba (1999).

The exact download URL, SHA-256, retrieval date, and sample composition are
recorded in `lalonde_provenance.json`. The source distribution is available at
https://github.com/kosukeimai/MatchIt and the data documentation at
https://kosukeimai.github.io/MatchIt/reference/lalonde.html.

This project does not distribute third-party Python dependencies; they are
installed from their own distributions and retain their respective licenses.

## Hillstrom MineThatData email experiment

Kevin Hillstrom published the randomized email study and variable dictionary in 2008. This distribution contains our aggregate counts, outcome moments and analysis of that public release. The acquisition script obtains the individual-level archive directly from the pinned scikit-uplift data release. The project makes no grant of rights over the source customer records. [Original study](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Release mirror](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1)

# Dataset

The original dataset used to train this pipeline is **not included** in this repository. It was scraped from a third-party listings site whose Terms of Service prohibit redistribution.

## Bring your own data

Replace `data/listings.csv` with your own apartment-listings dataset following the schema in [`schema.md`](schema.md). Any CSV with the documented columns will work.

The training scripts default to `--data-path data/listings.csv`. Override with the `--data-path` flag if your file lives elsewhere.

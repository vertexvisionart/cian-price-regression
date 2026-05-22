# Apartment Price Regression — CatBoost Ensemble

Pipeline that learns apartment prices from listing features. Ensemble of CatBoost regressors with target encoding, log-target transform, and engineered feature interactions, blended with non-negative least-squares weights.

## Notes

- The original training dataset is **not included**. It was sourced from a third-party listings site whose ToS prohibits redistribution.
- The pipeline is reusable on any apartment-listings CSV that follows the schema in [`data/schema.md`](data/schema.md).
- Drop your CSV at `data/listings.csv` and run the training scripts.

## Stack

- Python 3.11+
- CatBoost (gradient boosting on decision trees)
- NumPy, pandas, scikit-learn (KFold CV, metrics)

## Quickstart

```bash
pip install -r requirements.txt
# place your dataset at data/listings.csv
python train_catboost.py --data-path data/listings.csv
```

Or run the stronger ensemble pipeline (three CatBoost models, blended OOF):

```bash
python train_catboost_ensemble.py --data-path data/listings.csv --iteration-scale 0.6
```

Optionally pre-filter dataset outliers:

```bash
python filter_outliers.py --data-path data/listings.csv --output-path data/listings_no_outliers.csv --profile suspicious
```

## What the pipeline does

- predicts `price` from listing-level features
- drops leakage-prone columns (`id`, `price_per_m2`)
- log-transforms the target (`log1p(price)`) during training
- engineers floor ratios, area shares, kitchen-to-living ratios, log distances, build-year buckets, and city-level interaction features
- runs 5-fold cross-validation
- reports RMSE, MAE, MAPE, R^2
- ensemble script blends a price-target model, an alternate-hyperparameter model, and a price-per-square-meter model

## Outputs

- `artifacts/catboost_price_model.cbm` — final single-model checkpoint
- `artifacts/metrics.json` — fold metrics and CV summary
- `artifacts/oof_predictions.csv` — out-of-fold predictions
- `artifacts/feature_importance.csv` — feature importances
- `artifacts_ensemble/*.cbm` — ensemble base models
- `artifacts_ensemble/metrics.json` — ensemble metrics and blend weights

## License

MIT, see [LICENSE](LICENSE).

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


TARGET_COLUMN = "price"
DROP_COLUMNS = ["id", "price", "price_per_m2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CatBoost model to predict apartment prices."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/listings.csv"),
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for metrics and trained models.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=4000,
        help="Maximum boosting iterations.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.03,
        help="CatBoost learning rate.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="CatBoost tree depth.",
    )
    parser.add_argument(
        "--l2-leaf-reg",
        type=float,
        default=5.0,
        help="L2 regularization coefficient.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in {path}.")
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    work_df = df.copy()

    work_df["floor_ratio"] = work_df["floor"] / work_df["floors_total"].replace(0, np.nan)
    work_df["is_top_floor"] = (work_df["floor"] == work_df["floors_total"]).astype("int8")
    work_df["is_first_floor"] = (work_df["floor"] == 1).astype("int8")
    work_df["house_age"] = 2026 - work_df["build_year"]

    y = work_df[TARGET_COLUMN].astype(float)
    X = work_df.drop(columns=DROP_COLUMNS, errors="ignore")

    categorical_columns = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_columns = [column for column in X.columns if column not in categorical_columns]

    for column in categorical_columns:
        X[column] = X[column].fillna("missing").astype(str)

    return X, y, categorical_columns, numeric_columns


def catboost_params(args: argparse.Namespace) -> dict:
    return {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "depth": args.depth,
        "l2_leaf_reg": args.l2_leaf_reg,
        "subsample": 0.8,
        "random_strength": 1.0,
        "min_data_in_leaf": 20,
        "bootstrap_type": "Bernoulli",
        "grow_policy": "SymmetricTree",
        "random_seed": args.random_seed,
        "od_type": "Iter",
        "od_wait": 200,
        "verbose": 200,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1.0, None))) * 100.0
    r2 = r2_score(y_true, y_pred)
    return {
        "rmse": rmse,
        "mae": float(mae),
        "mape": float(mape),
        "r2": float(r2),
    }


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    args: argparse.Namespace,
) -> tuple[list[dict], np.ndarray]:
    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.random_seed)
    oof_predictions = np.zeros(len(X), dtype=float)
    fold_metrics: list[dict] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = np.log1p(y.iloc[train_idx].to_numpy())
        y_valid_raw = y.iloc[valid_idx].to_numpy()

        train_pool = Pool(X_train, y_train, cat_features=categorical_columns)
        valid_pool = Pool(X_valid, np.log1p(y_valid_raw), cat_features=categorical_columns)

        model = CatBoostRegressor(**catboost_params(args))
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        valid_pred_log = model.predict(valid_pool)
        valid_pred = np.expm1(valid_pred_log)
        oof_predictions[valid_idx] = valid_pred

        metrics = regression_metrics(y_valid_raw, valid_pred)
        metrics["fold"] = fold
        metrics["best_iteration"] = int(model.get_best_iteration())
        fold_metrics.append(metrics)

        print(
            f"Fold {fold}: RMSE={metrics['rmse']:.2f}, "
            f"MAE={metrics['mae']:.2f}, MAPE={metrics['mape']:.2f}%, "
            f"R2={metrics['r2']:.4f}, best_iteration={metrics['best_iteration']}"
        )

    return fold_metrics, oof_predictions


def aggregate_metrics(fold_metrics: list[dict], y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    summary = {
        "cv_mean": {
            "rmse": float(np.mean([row["rmse"] for row in fold_metrics])),
            "mae": float(np.mean([row["mae"] for row in fold_metrics])),
            "mape": float(np.mean([row["mape"] for row in fold_metrics])),
            "r2": float(np.mean([row["r2"] for row in fold_metrics])),
            "best_iteration": float(np.mean([row["best_iteration"] for row in fold_metrics])),
        },
        "cv_std": {
            "rmse": float(np.std([row["rmse"] for row in fold_metrics])),
            "mae": float(np.std([row["mae"] for row in fold_metrics])),
            "mape": float(np.std([row["mape"] for row in fold_metrics])),
            "r2": float(np.std([row["r2"] for row in fold_metrics])),
        },
        "oof_metrics": regression_metrics(y_true, y_pred),
    }
    return summary


def fit_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    best_iterations: int,
    args: argparse.Namespace,
) -> CatBoostRegressor:
    params = catboost_params(args)
    params["iterations"] = max(best_iterations, 300)
    params["verbose"] = 200

    train_pool = Pool(X, np.log1p(y.to_numpy()), cat_features=categorical_columns)
    model = CatBoostRegressor(**params)
    model.fit(train_pool)
    return model


def save_outputs(
    output_dir: Path,
    fold_metrics: list[dict],
    summary: dict,
    oof_predictions: np.ndarray,
    y_true: np.ndarray,
    feature_names: list[str],
    model: CatBoostRegressor,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "fold_metrics": fold_metrics,
                "summary": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    oof_frame = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": oof_predictions,
            "residual": y_true - oof_predictions,
        }
    )
    oof_frame.to_csv(output_dir / "oof_predictions.csv", index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    model.save_model(output_dir / "catboost_price_model.cbm")


def main() -> None:
    args = parse_args()
    df = load_data(args.data_path)
    X, y, categorical_columns, numeric_columns = build_features(df)

    print(f"Rows: {len(df):,}")
    print(f"Features: {len(X.columns)}")
    print(f"Categorical columns: {categorical_columns}")
    print(f"Numeric columns: {numeric_columns}")
    print("Leakage-prone columns removed: ['id', 'price_per_m2']")

    fold_metrics, oof_predictions = cross_validate(X, y, categorical_columns, args)
    summary = aggregate_metrics(fold_metrics, y.to_numpy(), oof_predictions)

    print("\nCross-validation summary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    best_iterations = int(round(summary["cv_mean"]["best_iteration"]))
    model = fit_final_model(X, y, categorical_columns, best_iterations, args)
    save_outputs(
        output_dir=args.output_dir,
        fold_metrics=fold_metrics,
        summary=summary,
        oof_predictions=oof_predictions,
        y_true=y.to_numpy(),
        feature_names=X.columns.tolist(),
        model=model,
    )

    print(f"\nSaved artifacts to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

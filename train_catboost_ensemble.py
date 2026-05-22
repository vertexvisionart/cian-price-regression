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
DROP_COLUMNS = ["id", "price"]
YEAR_REFERENCE = 2026


def fill_groupwise_numeric(
    frame: pd.DataFrame,
    column: str,
    group_columns: list[str],
    fallback: float,
) -> None:
    group_median = frame.groupby(group_columns)[column].transform("median")
    frame[column] = frame[column].fillna(group_median).fillna(fallback)


def prepare_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    work_df = df.copy()

    categorical_columns = ["city", "house_type", "seller_type"]
    for column in categorical_columns:
        work_df[column] = work_df[column].fillna("missing").astype(str)

    numeric_columns = [
        "rooms",
        "area_living",
        "area_kitchen",
        "build_year",
        "balcony",
        "is_delivered",
        "nearest_metro_distance_km",
    ]
    for column in numeric_columns:
        work_df[f"{column}_missing"] = work_df[column].isna().astype("int8")

    fill_groupwise_numeric(
        work_df,
        column="rooms",
        group_columns=["city", "area_total_bucket"],
        fallback=float(work_df["rooms"].median()),
    )
    fill_groupwise_numeric(
        work_df,
        column="area_living",
        group_columns=["city", "rooms_bucket"],
        fallback=float(work_df["area_living"].median()),
    )
    fill_groupwise_numeric(
        work_df,
        column="area_kitchen",
        group_columns=["city", "rooms_bucket"],
        fallback=float(work_df["area_kitchen"].median()),
    )
    fill_groupwise_numeric(
        work_df,
        column="build_year",
        group_columns=["city", "is_new_building"],
        fallback=float(work_df["build_year"].median()),
    )

    work_df["balcony"] = work_df["balcony"].fillna(0)
    work_df["is_delivered"] = work_df["is_delivered"].fillna(work_df["is_new_building"].eq(0).astype(float))
    metro_fallback = pd.Series(
        np.where(work_df["has_metro"].eq(1), work_df["distance_to_center_km"], 99.0),
        index=work_df.index,
    )
    work_df["nearest_metro_distance_km"] = work_df["nearest_metro_distance_km"].fillna(metro_fallback)

    return work_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an ensemble of CatBoost models for apartment price prediction."
    )
    parser.add_argument("--data-path", type=Path, default=Path("data/listings.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_ensemble"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--iteration-scale", type=float, default=1.0)
    return parser.parse_args()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(
            np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1.0, None))) * 100.0
        ),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    work_df = df.copy()

    work_df["area_total_bucket"] = pd.cut(
        work_df["area_total"],
        bins=[0, 25, 40, 60, 90, 130, 200, 2000],
        labels=["xs", "s", "m", "l", "xl", "xxl", "lux"],
        include_lowest=True,
    ).astype("string")
    work_df["rooms_bucket"] = work_df["rooms"].fillna(-1).astype(float).round().astype("int64").astype("string")
    work_df = prepare_missing_values(work_df)

    safe_rooms = work_df["rooms"].replace(-1, np.nan)
    safe_area_total = work_df["area_total"].replace(0, np.nan)
    safe_floors_total = work_df["floors_total"].replace(0, np.nan)

    work_df["floor_ratio"] = work_df["floor"] / safe_floors_total
    work_df["floor_from_top"] = work_df["floors_total"] - work_df["floor"]
    work_df["is_first_floor"] = (work_df["floor"] == 1).astype("int8")
    work_df["is_top_floor"] = (work_df["floor"] == work_df["floors_total"]).astype("int8")
    work_df["is_low_floor"] = (work_df["floor_ratio"] <= 0.25).astype("int8")
    work_df["is_high_floor"] = (work_df["floor_ratio"] >= 0.75).astype("int8")

    work_df["house_age"] = YEAR_REFERENCE - work_df["build_year"]
    work_df["is_future_building"] = (work_df["house_age"] < 0).astype("int8")
    work_df["build_year_group"] = pd.cut(
        work_df["build_year"],
        bins=[0, 1950, 1980, 2000, 2010, 2020, 2035],
        labels=["pre_1950", "1950_1980", "1980_2000", "2000_2010", "2010_2020", "2020_plus"],
    ).astype("string")

    work_df["area_per_room"] = work_df["area_total"] / safe_rooms
    work_df["is_studio"] = work_df["rooms"].eq(0).astype("int8")
    work_df["living_share"] = work_df["area_living"] / safe_area_total
    work_df["kitchen_share"] = work_df["area_kitchen"] / safe_area_total
    work_df["non_living_area"] = work_df["area_total"] - work_df["area_living"]
    work_df["extra_area"] = work_df["area_total"] - work_df["area_living"] - work_df["area_kitchen"]
    work_df["kitchen_to_living_ratio"] = work_df["area_kitchen"] / work_df["area_living"].replace(0, np.nan)
    work_df["rooms_x_floor"] = work_df["rooms"] * work_df["floor"]
    work_df["area_x_floor"] = work_df["area_total"] * work_df["floor"]
    work_df["log_area_total"] = np.log1p(work_df["area_total"])
    work_df["log_distance_to_center"] = np.log1p(work_df["distance_to_center_km"])
    work_df["log_nearest_metro_distance"] = np.log1p(work_df["nearest_metro_distance_km"])

    work_df["has_balcony"] = work_df["balcony"].fillna(0).gt(0).astype("int8")
    work_df["metro_access_flag"] = (
        work_df["has_metro"].fillna(0).eq(1) & work_df["nearest_metro_distance_km"].fillna(99).lt(1.0)
    ).astype("int8")

    work_df["city_house_type"] = (
        work_df["city"].fillna("missing").astype(str) + "__" + work_df["house_type"].fillna("missing").astype(str)
    )
    work_df["city_seller_type"] = (
        work_df["city"].fillna("missing").astype(str)
        + "__"
        + work_df["seller_type"].fillna("missing").astype(str)
    )
    work_df["city_rooms_bucket"] = work_df["city"].astype(str) + "__" + work_df["rooms_bucket"].astype(str)

    y = work_df[TARGET_COLUMN].astype(float)
    X = work_df.drop(columns=DROP_COLUMNS, errors="ignore")

    categorical_columns = X.select_dtypes(include=["object", "string"]).columns.tolist()
    for column in categorical_columns:
        X[column] = X[column].fillna("missing").astype(str)

    return X, y, categorical_columns


def model_configs(seed: int, iteration_scale: float) -> list[dict]:
    def scaled(value: int) -> int:
        return max(800, int(round(value * iteration_scale)))

    common = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": seed,
        "od_type": "Iter",
        "od_wait": 250,
        "verbose": 0,
        "allow_writing_files": False,
    }
    return [
        {
            "name": "price_main",
            "target": "price",
            "transform": "log",
            "params": {
                **common,
                "iterations": scaled(3200),
                "learning_rate": 0.03,
                "depth": 8,
                "l2_leaf_reg": 5.0,
                "subsample": 0.8,
                "bootstrap_type": "Bernoulli",
                "min_data_in_leaf": 20,
            },
        },
        {
            "name": "price_alt",
            "target": "price",
            "transform": "log",
            "params": {
                **common,
                "iterations": scaled(2400),
                "learning_rate": 0.05,
                "depth": 10,
                "l2_leaf_reg": 7.0,
                "subsample": 0.85,
                "bootstrap_type": "Bernoulli",
                "min_data_in_leaf": 30,
                "random_strength": 1.5,
            },
        },
        {
            "name": "ppm_model",
            "target": "ppm",
            "transform": "log",
            "params": {
                **common,
                "iterations": scaled(2800),
                "learning_rate": 0.035,
                "depth": 8,
                "l2_leaf_reg": 6.0,
                "subsample": 0.8,
                "bootstrap_type": "Bernoulli",
                "min_data_in_leaf": 20,
            },
        },
    ]


def fit_single_fold_model(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    categorical_columns: list[str],
    params: dict,
) -> tuple[CatBoostRegressor, np.ndarray]:
    train_pool = Pool(X_train, y_train, cat_features=categorical_columns)
    valid_pool = Pool(X_valid, y_valid, cat_features=categorical_columns)
    model = CatBoostRegressor(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    predictions = model.predict(valid_pool)
    return model, predictions


def encode_target(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log":
        return np.log1p(values)
    return values


def decode_target(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log":
        return np.expm1(values)
    return values


def non_negative_blend_weights(y_true: np.ndarray, prediction_matrix: np.ndarray) -> np.ndarray:
    raw_weights, *_ = np.linalg.lstsq(prediction_matrix, y_true, rcond=None)
    raw_weights = np.clip(raw_weights, 0.0, None)
    if raw_weights.sum() == 0:
        return np.full(prediction_matrix.shape[1], 1.0 / prediction_matrix.shape[1])
    return raw_weights / raw_weights.sum()


def cross_validate_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict, np.ndarray]:
    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.random_seed)
    configs = model_configs(args.random_seed, args.iteration_scale)
    oof_predictions = {config["name"]: np.zeros(len(X), dtype=float) for config in configs}
    fold_rows: list[dict] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train_price = y.iloc[train_idx].to_numpy()
        y_valid_price = y.iloc[valid_idx].to_numpy()

        for config in configs:
            if config["target"] == "price":
                fit_y_train = encode_target(y_train_price, config["transform"])
                fit_y_valid = encode_target(y_valid_price, config["transform"])
                _, valid_pred_encoded = fit_single_fold_model(
                    X_train,
                    X_valid,
                    fit_y_train,
                    fit_y_valid,
                    categorical_columns,
                    config["params"],
                )
                valid_pred = decode_target(valid_pred_encoded, config["transform"])
            else:
                ppm_train = y_train_price / np.clip(X_train["area_total"].to_numpy(), 1.0, None)
                ppm_valid = y_valid_price / np.clip(X_valid["area_total"].to_numpy(), 1.0, None)
                fit_y_train = encode_target(ppm_train, config["transform"])
                fit_y_valid = encode_target(ppm_valid, config["transform"])
                _, valid_ppm_encoded = fit_single_fold_model(
                    X_train,
                    X_valid,
                    fit_y_train,
                    fit_y_valid,
                    categorical_columns,
                    config["params"],
                )
                valid_ppm = decode_target(valid_ppm_encoded, config["transform"])
                valid_pred = valid_ppm * np.clip(X_valid["area_total"].to_numpy(), 1.0, None)

            oof_predictions[config["name"]][valid_idx] = valid_pred
            metrics = regression_metrics(y_valid_price, valid_pred)
            fold_rows.append({"fold": fold, "model": config["name"], **metrics})
            print(
                f"Fold {fold} {config['name']}: RMSE={metrics['rmse']:.2f}, "
                f"MAE={metrics['mae']:.2f}, MAPE={metrics['mape']:.2f}%, R2={metrics['r2']:.4f}"
            , flush=True)

    prediction_matrix = np.column_stack([oof_predictions[config["name"]] for config in configs])
    blend_weights = non_negative_blend_weights(y.to_numpy(), prediction_matrix)
    ensemble_oof = prediction_matrix @ blend_weights

    summary = {
        "base_model_metrics": {
            config["name"]: regression_metrics(y.to_numpy(), oof_predictions[config["name"]])
            for config in configs
        },
        "ensemble_metrics": regression_metrics(y.to_numpy(), ensemble_oof),
        "blend_weights": {
            config["name"]: float(weight) for config, weight in zip(configs, blend_weights, strict=True)
        },
        "fold_metrics": fold_rows,
    }
    return oof_predictions, summary, ensemble_oof


def fit_full_models(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    args: argparse.Namespace,
) -> dict[str, CatBoostRegressor]:
    fitted_models: dict[str, CatBoostRegressor] = {}
    configs = model_configs(args.random_seed, args.iteration_scale)

    for config in configs:
        if config["target"] == "price":
            target = encode_target(y.to_numpy(), config["transform"])
        else:
            target = encode_target(y.to_numpy() / np.clip(X["area_total"].to_numpy(), 1.0, None), config["transform"])

        pool = Pool(X, target, cat_features=categorical_columns)
        model = CatBoostRegressor(**config["params"])
        model.fit(pool)
        fitted_models[config["name"]] = model

    return fitted_models


def save_outputs(
    output_dir: Path,
    summary: dict,
    ensemble_oof: np.ndarray,
    oof_predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    models: dict[str, CatBoostRegressor],
    feature_names: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    oof_frame = pd.DataFrame({"y_true": y_true, "ensemble_pred": ensemble_oof})
    for model_name, preds in oof_predictions.items():
        oof_frame[model_name] = preds
    oof_frame["ensemble_residual"] = y_true - ensemble_oof
    oof_frame.to_csv(output_dir / "oof_predictions.csv", index=False)

    for model_name, model in models.items():
        model.save_model(output_dir / f"{model_name}.cbm")
        feature_importance = pd.DataFrame(
            {"feature": feature_names, "importance": model.get_feature_importance()}
        ).sort_values("importance", ascending=False)
        feature_importance.to_csv(output_dir / f"{model_name}_feature_importance.csv", index=False)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    X, y, categorical_columns = build_features(df)

    print(f"Rows: {len(df):,}", flush=True)
    print(f"Feature count: {len(X.columns)}", flush=True)
    print(f"Categorical columns: {categorical_columns}", flush=True)

    oof_predictions, summary, ensemble_oof = cross_validate_ensemble(X, y, categorical_columns, args)
    print("\nOOF metrics", flush=True)
    print(json.dumps(summary["base_model_metrics"], ensure_ascii=False, indent=2), flush=True)
    print("\nEnsemble", flush=True)
    print(json.dumps(summary["ensemble_metrics"], ensure_ascii=False, indent=2), flush=True)
    print("\nBlend weights", flush=True)
    print(json.dumps(summary["blend_weights"], ensure_ascii=False, indent=2), flush=True)

    models = fit_full_models(X, y, categorical_columns, args)
    save_outputs(
        output_dir=args.output_dir,
        summary=summary,
        ensemble_oof=ensemble_oof,
        oof_predictions=oof_predictions,
        y_true=y.to_numpy(),
        models=models,
        feature_names=X.columns.tolist(),
    )
    print(f"\nSaved artifacts to: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()

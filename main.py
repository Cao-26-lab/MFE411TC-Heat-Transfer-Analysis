"""
MFE411TC Coursework 2
Machine Learning-Based Prediction of Heat Transfer Coefficient
Case 1: Heat Transfer Data
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("data", "boiling_data.xlsx")
RESULTS_DIR = "results"
RANDOM_STATE = 42
TARGET = "h_W_m2K"

NUMERIC_FEATURES = [
    "T_sat_K", "P_sat_Pa", "G_kg_m2s",
    "q_kW_m2", "Dh_mm", "quality"
]
CATEGORICAL_FEATURES = ["refrigerant"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def evaluate_model(y_true, y_pred):
    """Calculate regression evaluation metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    nonzero = y_true_array != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(
                (y_true_array[nonzero] - y_pred_array[nonzero])
                / y_true_array[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse,
        "MAPE_percent": mape
    }


def create_model(model_type):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])

    if model_type == "Linear Regression":
        regressor = LinearRegression()
    else:
        regressor = RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
            n_jobs=-1
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])


def save_prediction_plot(y_true, y_pred, title, filename):
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.4)
    lower = min(np.min(y_true), np.min(y_pred))
    upper = max(np.max(y_true), np.max(y_pred))
    plt.plot([lower, upper], [lower, upper], "r--",
             label="Perfect prediction")
    plt.xlabel("Actual heat transfer coefficient")
    plt.ylabel("Predicted heat transfer coefficient")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=300)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("MFE411TC Coursework 2")
    print("Heat Transfer Coefficient Prediction")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Please check that boiling_data.xlsx is inside the data folder."
        )

    print("\nLoading dataset...")
    df = pd.read_excel(DATA_PATH, sheet_name="All_Data", header=1)

    required_columns = FEATURES + [TARGET, "source_sheet"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[required_columns].copy().drop_duplicates()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET, "source_sheet"])
    df = df.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)

    print(f"Dataset rows after cleaning: {len(df)}")
    print(f"Number of source sheets: {df['source_sheet'].nunique()}")
    print(f"Missing target values: {df[TARGET].isna().sum()}")

    X = df[FEATURES]
    y = df[TARGET]
    groups = df["source_sheet"]

    # Random train-test split
    print("\nRunning random train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    random_results = []
    for model_name in ["Linear Regression", "Random Forest"]:
        print(f"Training {model_name}...")
        model = create_model(model_name)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = evaluate_model(y_test, predictions)
        metrics["Model"] = model_name
        random_results.append(metrics)
        print(metrics)

        if model_name == "Random Forest":
            save_prediction_plot(
                y_test, predictions,
                "Random Split: Actual vs Predicted",
                "prediction_plot.png"
            )

            feature_names = (
                model.named_steps["preprocessor"].get_feature_names_out()
            )
            importance = model.named_steps["model"].feature_importances_
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            }).sort_values("Importance", ascending=False)

            importance_df.to_csv(
                os.path.join(RESULTS_DIR, "feature_importance.csv"),
                index=False
            )
            plt.figure(figsize=(9, 6))
            plt.barh(
                importance_df["Feature"].head(15)[::-1],
                importance_df["Importance"].head(15)[::-1]
            )
            plt.xlabel("Feature Importance")
            plt.title("Random Forest Feature Importance")
            plt.tight_layout()
            plt.savefig(
                os.path.join(RESULTS_DIR, "feature_importance.png"),
                dpi=300
            )
            plt.close()

            residuals = np.asarray(y_test) - predictions
            plt.figure(figsize=(7, 6))
            plt.scatter(predictions, residuals, alpha=0.4)
            plt.axhline(0, color="red", linestyle="--")
            plt.xlabel("Predicted values")
            plt.ylabel("Residuals")
            plt.title("Random Forest Residual Analysis")
            plt.tight_layout()
            plt.savefig(
                os.path.join(RESULTS_DIR, "residual_analysis.png"),
                dpi=300
            )
            plt.close()

    random_results_df = pd.DataFrame(random_results)
    random_results_df.to_csv(
        os.path.join(RESULTS_DIR, "random_split_results.csv"),
        index=False
    )

    # Grouped train-test split
    print("\nRunning grouped train-test split...")
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=RANDOM_STATE
    )
    train_index, test_index = next(splitter.split(X, y, groups))

    X_train_group = X.iloc[train_index]
    X_test_group = X.iloc[test_index]
    y_train_group = y.iloc[train_index]
    y_test_group = y.iloc[test_index]
    groups_train = groups.iloc[train_index]
    groups_test = groups.iloc[test_index]

    print(f"Training rows: {len(X_train_group)}")
    print(f"Testing rows: {len(X_test_group)}")
    print(f"Training source sheets: {groups_train.nunique()}")
    print(f"Testing source sheets: {groups_test.nunique()}")
    overlap = set(groups_train) & set(groups_test)
    print("Source overlap:", len(overlap))

    grouped_results = []
    grouped_rf_predictions = None

    for model_name in ["Linear Regression", "Random Forest"]:
        print(f"Training grouped {model_name}...")
        model = create_model(model_name)
        model.fit(X_train_group, y_train_group)
        predictions = model.predict(X_test_group)

        metrics = evaluate_model(y_test_group, predictions)
        metrics["Model"] = model_name
        grouped_results.append(metrics)
        print(metrics)

        if model_name == "Random Forest":
            grouped_rf_predictions = predictions
            save_prediction_plot(
                y_test_group, predictions,
                "Grouped Split: Actual vs Predicted",
                "grouped_validation_plot.png"
            )

            feature_names = (
                model.named_steps["preprocessor"].get_feature_names_out()
            )
            importance = model.named_steps["model"].feature_importances_
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            }).sort_values("Importance", ascending=False)

            importance_df.to_csv(
                os.path.join(RESULTS_DIR, "grouped_feature_importance.csv"),
                index=False
            )
            plt.figure(figsize=(9, 6))
            plt.barh(
                importance_df["Feature"].head(15)[::-1],
                importance_df["Importance"].head(15)[::-1]
            )
            plt.xlabel("Feature Importance")
            plt.title("Grouped Random Forest Feature Importance")
            plt.tight_layout()
            plt.savefig(
                os.path.join(RESULTS_DIR, "grouped_feature_importance.png"),
                dpi=300
            )
            plt.close()

    grouped_results_df = pd.DataFrame(grouped_results)
    grouped_results_df.to_csv(
        os.path.join(RESULTS_DIR, "grouped_split_results.csv"),
        index=False
    )

    # Refrigerant generalisation analysis
    print("\nAnalysing refrigerant generalisation...")
    train_refrigerants = set(
        X_train_group["refrigerant"].dropna().unique()
    )
    test_refrigerants = X_test_group["refrigerant"].fillna("Unknown")
    seen_mask = test_refrigerants.isin(train_refrigerants).to_numpy()
    actual = y_test_group.to_numpy()
    predicted = grouped_rf_predictions

    generalisation_results = []
    for category, mask in [
        ("Seen refrigerants", seen_mask),
        ("Unseen refrigerants", ~seen_mask)
    ]:
        if mask.sum() == 0:
            continue
        result = evaluate_model(actual[mask], predicted[mask])
        result["Category"] = category
        result["Sample_Count"] = int(mask.sum())
        generalisation_results.append(result)

    pd.DataFrame(generalisation_results).to_csv(
        os.path.join(
            RESULTS_DIR, "refrigerant_generalisation_analysis.csv"
        ),
        index=False
    )

    # Source sheet error analysis
    print("\nAnalysing errors by source sheet...")
    source_analysis = pd.DataFrame({
        "source_sheet": groups_test.to_numpy(),
        "Actual": actual,
        "Predicted": predicted
    })
    source_analysis["Absolute_Error"] = np.abs(
        source_analysis["Actual"] - source_analysis["Predicted"]
    )
    source_summary = (
        source_analysis.groupby("source_sheet")
        .agg(
            Sample_Count=("Actual", "count"),
            Actual_Mean=("Actual", "mean"),
            Predicted_Mean=("Predicted", "mean"),
            MAE=("Absolute_Error", "mean")
        )
        .reset_index()
    )
    source_summary.to_csv(
        os.path.join(RESULTS_DIR, "source_sheet_error_analysis.csv"),
        index=False
    )

    # Combined model comparison
    random_results_df["Validation"] = "Random Split"
    grouped_results_df["Validation"] = "Grouped Split"
    comparison_df = pd.concat(
        [random_results_df, grouped_results_df],
        ignore_index=True
    )
    comparison_df.to_csv(
        os.path.join(RESULTS_DIR, "model_comparison_results.csv"),
        index=False
    )

    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("\nRandom split results:")
    print(random_results_df.to_string(index=False))
    print("\nGrouped split results:")
    print(grouped_results_df.to_string(index=False))
    print("\nAll result files saved in the results folder.")
    print(
        "\nGrouped validation tests generalisation to unseen source sheets."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nPROGRAM ERROR")
        print(error)
        print(
            "\nPlease check the dataset location, "
            "column names and installed packages."
        )

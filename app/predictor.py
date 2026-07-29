import pandas as pd
import numpy as np


def normalize_key(val):
    """Normalize sponsor key by removing prefixes and leading zeros."""
    if pd.isna(val):
        return np.nan

    digits = "".join(filter(str.isdigit, str(val)))

    return int(digits) if digits else np.nan


def predict_from_json(
    input_json,
    sponsor_master_path,
    train_data,
    xgb_model,
    feature_cols,
    train_ranges,
):
    """
    Predict Grant Risk from JSON input.
    """

    # ---------------------------------------
    # Convert JSON to DataFrame
    # ---------------------------------------

    if isinstance(input_json, dict):
        df = pd.DataFrame([input_json])
    else:
        df = pd.DataFrame(input_json)

    # ---------------------------------------
    # Convert Date Columns
    # ---------------------------------------

    date_columns = [
        "VALID_FROM",
        "VALID_TO",
        "POST_DATE",
    ]

    for col in date_columns:
        df[col] = pd.to_datetime(df[col])

    # ---------------------------------------
    # Read Sponsor Master
    # ---------------------------------------

    sponsor_master = pd.read_csv(sponsor_master_path)

    df["SPONSOR_KEY"] = df["SPONSOR_NO"].apply(normalize_key)

    sponsor_master["SPONSOR_KEY"] = sponsor_master["SPONSOR_NO"].apply(
        normalize_key
    )

    sponsor_master = sponsor_master[
        [
            "SPONSOR_KEY",
            "SPONSOR_NAME",
            "SPONSOR_TYPE",
        ]
    ].drop_duplicates("SPONSOR_KEY")

    df = df.merge(
        sponsor_master,
        on="SPONSOR_KEY",
        how="left",
    )

    df["SPONSOR_TYPE"] = df["SPONSOR_TYPE"].fillna("LOCAL")

    df["SPONSOR_NAME"] = df["SPONSOR_NAME"].fillna(df["SPONSOR_NO"])

    # ---------------------------------------
    # Historical Statistics
    # ---------------------------------------

    overall_avg_lag = train_data["DRAWDOWN_LAG_DAYS"].mean()

    sponsor_avg_lag = train_data.groupby(
        "SPONSOR_NO"
    )["DRAWDOWN_LAG_DAYS"].mean()

    program_avg_lag = train_data.groupby(
        "GRPROG"
    )["DRAWDOWN_LAG_DAYS"].mean()

    # ---------------------------------------
    # Feature Engineering
    # ---------------------------------------

    df["GRANT_AGE_AT_POSTING_DAYS"] = (
        df["POST_DATE"] - df["VALID_FROM"]
    ).dt.days

    df["DAYS_TO_EXPIRY_AT_POSTING"] = (
        df["VALID_TO"] - df["POST_DATE"]
    ).dt.days

    df["IS_EXPIRING_SOON_AT_POSTING"] = (
        df["DAYS_TO_EXPIRY_AT_POSTING"] <= 90
    ).astype(int)

    df["IS_SYNTHETIC_DATA_ANOMALY"] = (
        df["POST_DATE"] < df["VALID_FROM"]
    ).astype(int)

    df["GRANT_UTILIZATION_PCT"] = (
        df["AMOUNT"] / df["TOTAL_AWARD"]
    ) * 100

    df["SPONSOR_HIST_AVG_LAG"] = (
        df["SPONSOR_NO"]
        .map(sponsor_avg_lag)
        .fillna(overall_avg_lag)
    )

    df["PROGRAM_HIST_AVG_LAG"] = (
        df["GRPROG"]
        .map(program_avg_lag)
        .fillna(overall_avg_lag)
    )

    # ---------------------------------------
    # One-Hot Encoding
    # ---------------------------------------

    categorical_columns = [
        "SPONSOR_TYPE",
        "GRANTTYPE",
    ]

    model_df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True,
    )

    model_df = model_df.reindex(
        columns=feature_cols,
        fill_value=0,
    )

    # ---------------------------------------
    # Out-of-Training Range Detection
    # ---------------------------------------

    out_of_range = pd.Series(
        False,
        index=df.index,
    )

    check_cols = [
        "GRANT_AGE_AT_POSTING_DAYS",
        "SPONSOR_HIST_AVG_LAG",
        "PROGRAM_HIST_AVG_LAG",
        "AMOUNT",
    ]

    for col in check_cols:

        if col in train_ranges.columns:

            out_of_range |= (
                (model_df[col] < train_ranges.loc["min", col])
                |
                (model_df[col] > train_ranges.loc["max", col])
            )

    # ---------------------------------------
    # Prediction
    # ---------------------------------------

    probabilities = xgb_model.predict_proba(model_df)[:, 1]

    df["RISK_PROBABILITY"] = probabilities

    df["RISK_LEVEL"] = pd.cut(
        probabilities,
        bins=[0, 0.3, 0.6, 1.0],
        labels=[
            "Low",
            "Medium",
            "High",
        ],
    )

    df["IS_OUT_OF_TRAINING_RANGE"] = out_of_range

    # ---------------------------------------
    # Return JSON
    # ---------------------------------------

    results = []

    for _, row in df.iterrows():

        results.append(
            {
                "GRANT_NBR": row["GRANT_NBR"],
                "SPONSOR_NO": row["SPONSOR_NO"],
                "SPONSOR_NAME": row["SPONSOR_NAME"],
                "GRPROG": row["GRPROG"],
                "AMOUNT": float(row["AMOUNT"]),
                "RISK_LEVEL": str(row["RISK_LEVEL"]),
                "RISK_PROBABILITY": round(
                    float(row["RISK_PROBABILITY"]),
                    4,
                ),
                "IS_OUT_OF_TRAINING_RANGE": bool(
                    row["IS_OUT_OF_TRAINING_RANGE"]
                ),
            }
        )

    return results
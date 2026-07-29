import pandas as pd


def create_features(
    df,
    sponsor_avg_lag,
    program_avg_lag,
    overall_avg_lag,
):
    """
    Perform feature engineering for Grant Risk Prediction.

    Parameters
    ----------
    df : pandas.DataFrame
        Input grant dataframe.

    sponsor_avg_lag : pandas.Series
        Historical average lag grouped by sponsor.

    program_avg_lag : pandas.Series
        Historical average lag grouped by program.

    overall_avg_lag : float
        Overall historical average lag.

    Returns
    -------
    pandas.DataFrame
        DataFrame with engineered features.
    """

    # -------------------------------------------------------
    # Date Features
    # -------------------------------------------------------

    df["GRANT_AGE_AT_POSTING_DAYS"] = (
        df["POST_DATE"] - df["VALID_FROM"]
    ).dt.days

    df["DAYS_TO_EXPIRY_AT_POSTING"] = (
        df["VALID_TO"] - df["POST_DATE"]
    ).dt.days

    # -------------------------------------------------------
    # Binary Features
    # -------------------------------------------------------

    df["IS_EXPIRING_SOON_AT_POSTING"] = (
        df["DAYS_TO_EXPIRY_AT_POSTING"] <= 90
    ).astype(int)

    df["IS_SYNTHETIC_DATA_ANOMALY"] = (
        df["POST_DATE"] < df["VALID_FROM"]
    ).astype(int)

    # -------------------------------------------------------
    # Business Features
    # -------------------------------------------------------

    df["GRANT_UTILIZATION_PCT"] = (
        df["AMOUNT"] / df["TOTAL_AWARD"]
    ) * 100

    # -------------------------------------------------------
    # Historical Features
    # -------------------------------------------------------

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

    return df
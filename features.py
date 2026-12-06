import pandas as pd


def build_recharge_features(
    subscribers,
    recharges,
    start_date="2025-10-01",
    end_date="2026-03-31",
    as_of_date="2026-03-31"
):
    """
    Build the six-month recharge features required for churn modelling
    and retention brief generation.
    """

    # Work on copies so the original DataFrames are not modified.
    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert recharge dates.
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Define the required six-month period.
    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)

    # Keep recharge records within the required period.
    recharges_6m = recharges[
        (recharges["recharge_date"] >= start_date) &
        (recharges["recharge_date"] <= end_date)
    ].copy()

    # Count successful recharges for each subscriber.
    success_counts = (
        recharges_6m[recharges_6m["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges for each subscriber.
    failed_counts = (
        recharges_6m[recharges_6m["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find each subscriber's last successful recharge.
    last_success = (
        recharges_6m[recharges_6m["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Join recharge features to subscriber records.
    model_data = subscribers.copy()

    model_data = model_data.join(
        success_counts,
        on="subscriber_id"
    )

    model_data = model_data.join(
        failed_counts,
        on="subscriber_id"
    )

    model_data = model_data.join(
        last_success.rename("last_success_date"),
        on="subscriber_id"
    )

    # Subscribers without recharge rows receive zero counts.
    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0).astype(int)
    )

    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0).astype(int)
    )

    # Calculate recency using the specified as-of date.
    as_of_date = pd.Timestamp(as_of_date)

    model_data["recency_days"] = (
        as_of_date - model_data["last_success_date"]
    ).dt.days

    # Remove the intermediate date column.
    model_data = model_data.drop(
        columns=["last_success_date"]
    )

    return model_data
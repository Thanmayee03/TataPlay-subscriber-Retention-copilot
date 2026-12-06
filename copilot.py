import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

from typing import Literal
from pydantic import BaseModel, ValidationError

import mock_llm
import llm_client

from llm_client import call_llm
from features import build_recharge_features

from policy_rag import (
    load_policy_chunks,
    create_vector_collection,
    retrieve
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATABASE_FILE = "data/tataplay.db"
MODEL_FILE = "outputs/churn_model.joblib"
PRIORITY_FILE = "outputs/retention_priority.csv"
SEGMENTS_FILE = "outputs/segments.csv"
OUTPUT_FILE = "outputs/retention_briefs.jsonl"

AS_OF_DATE = "2026-03-31"
START_DATE = "2025-10-01"
END_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Shared resources used by build_brief(subscriber_id).
BRIEF_CONTEXT = {}


# ============================================================
# 2. STRUCTURED OUTPUT MODEL
# ============================================================

class RetentionBrief(BaseModel):
    """Validate the structured retention brief returned by the model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ============================================================
# 3. READ SUBSCRIBER FACTS FROM SQLITE
# ============================================================

def get_subscriber_facts(connection, subscriber_id):
    """
    Read subscriber tenure and six-month failed recharge
    count from the SQLite database.
    """

    query = """
        SELECT
            s.subscriber_id,
            s.tenure_months,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed'
                         AND r.recharge_date >= ?
                         AND r.recharge_date <= ?
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m

        FROM subscribers AS s

        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id

        WHERE s.subscriber_id = ?

        GROUP BY
            s.subscriber_id,
            s.tenure_months
    """

    result = pd.read_sql_query(
        query,
        connection,
        params=(START_DATE, END_DATE, subscriber_id)
    )

    if result.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} was not found in SQLite."
        )

    return result.iloc[0]


# ============================================================
# 4. DETERMINE RISK BAND
# ============================================================

def determine_risk_band(probability):
    """
    Assign a risk band using the specified probability thresholds.
    """

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# ============================================================
# 5. BUILD THE POLICY QUERY
# ============================================================

def build_policy_query(risk_band, tenure_months, n_failed):
    """
    Construct the policy retrieval query using subscriber facts.
    """

    return (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )


# ============================================================
# 6. BUILD MODEL MESSAGES
# ============================================================

def build_brief_messages(
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    segment,
    retrieved
):
    """
    Build the facts and policy-context message for the brief.
    """

    context_parts = []

    for item in retrieved:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    policy_context = "\n\n".join(context_parts)

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n"
        "\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    system_message = (
        "RETENTION BRIEF. Return only a valid JSON object with "
        "the fields subscriber_id, risk_band, recommended_action, "
        "and policy_source. Use only the supplied policy context. "
        "Do not invent or add retention offers."
    )

    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


# ============================================================
# 7. DETERMINE THE POLICY-PERMITTED ACTION
# ============================================================

def expected_recommended_action(risk_band, tenure_months, n_failed):
    """
    Determine the action permitted by the supplied retention policy.
    """

    if risk_band == "High" and n_failed >= 3:
        return (
            "Offer an auto-renew setup call and a 7 day "
            "grace extension."
        )

    if risk_band == "High" and tenure_months >= 12:
        return (
            "Offer a loyalty discount of 15 percent on the "
            "next three recharges."
        )

    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return (
        "No retention offer applies; keep monitoring the account."
    )


# ============================================================
# 8. GENERATE AND VALIDATE THE BRIEF
# ============================================================

def generate_validated_brief(
    messages,
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    retrieved
):
    """
    Generate a structured brief and retry up to two times
    if JSON, Pydantic, or consistency validation fails.
    """

    conversation = list(messages)

    retrieved_sources = {
        item["source"]
        for item in retrieved
    }

    expected_action = expected_recommended_action(
        risk_band,
        tenure_months,
        n_failed
    )

    last_error = None

    for attempt in range(1, 4):

        response = call_llm(
            conversation,
            temperature=0.0,
            max_tokens=300
        )

        try:
            parsed_json = json.loads(response)

            brief = RetentionBrief.model_validate(
                parsed_json
            )

            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber_id does not match."
                )

            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match."
                )

            if brief.policy_source not in retrieved_sources:
                raise ValueError(
                    "Policy source is not among retrieved files."
                )

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError(
                    "Brief must cite the retention policy."
                )

            if brief.recommended_action != expected_action:
                raise ValueError(
                    "Recommended action does not follow "
                    "the retention policy rule."
                )

            return brief, attempt, None

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError
        ) as error:

            last_error = str(error)

            if attempt == 3:
                break

            conversation.append({
                "role": "assistant",
                "content": response
            })

            original_user_message = messages[1]["content"]

            conversation.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR:\n"
                    f"{last_error}\n\n"
                    "Please correct the response using the "
                    "original facts and policy context below.\n\n"
                    f"{original_user_message}"
                )
            })

    return None, 3, last_error


# ============================================================
# 9. INTERNAL IMPLEMENTATION FOR ONE SUBSCRIBER
# ============================================================

def _build_brief_with_context(
    subscriber_id,
    connection,
    subscribers,
    recharges,
    model,
    feature_table,
    segments,
    collection,
    priority_data
):
    """
    Build and validate a retention brief for one subscriber.
    """

    # A. Read subscriber facts from SQLite.

    sql_facts = get_subscriber_facts(
        connection,
        subscriber_id
    )

    tenure_months = int(sql_facts["tenure_months"])
    n_failed = int(sql_facts["n_failed_6m"])

    # B. Obtain features using the shared Part B function.

    feature_row = feature_table.loc[
        feature_table["subscriber_id"] == subscriber_id
    ]

    if feature_row.empty:
        raise ValueError(
            f"Features not found for {subscriber_id}."
        )

    feature_row = feature_row.iloc[[0]].copy()

    feature_row = feature_row.replace(
        {None: np.nan}
    )

    if int(feature_row.iloc[0]["tenure_months"]) != tenure_months:
        raise ValueError(
            f"Tenure mismatch for {subscriber_id}."
        )

    if int(feature_row.iloc[0]["n_failed_6m"]) != n_failed:
        raise ValueError(
            f"Failed recharge count mismatch for {subscriber_id}."
        )

    X = feature_row[MODEL_FEATURES]

    # C. Rescore using the saved Part B model.

    model_probability = float(
        model.predict_proba(X)[0, 1]
    )

    priority_row = priority_data.loc[
        priority_data["subscriber_id"] == subscriber_id
    ]

    if priority_row.empty:
        raise ValueError(
            f"Priority score not found for {subscriber_id}."
        )

    priority_probability = float(
        priority_row.iloc[0]["churn_probability"]
    )

    if round(model_probability, 4) != round(
        priority_probability, 4
    ):
        raise ValueError(
            f"Model probability mismatch for {subscriber_id}: "
            f"model={model_probability:.6f}, "
            f"priority={priority_probability:.6f}"
        )

    risk_band = determine_risk_band(
        priority_probability
    )

    # D. Obtain the Part C segment.

    segment_row = segments.loc[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(
            f"Segment not found for {subscriber_id}."
        )

    segment = str(
        segment_row.iloc[0]["segment_name"]
    )

    # E. Retrieve the three most relevant policy chunks.

    query = build_policy_query(
        risk_band,
        tenure_months,
        n_failed
    )

    retrieved = retrieve(
        collection,
        query,
        k=3
    )

    if len(retrieved) != 3:
        raise ValueError(
            f"Expected three policy chunks for {subscriber_id}."
        )

    # F. Generate and validate the brief.

    messages = build_brief_messages(
        subscriber_id,
        risk_band,
        tenure_months,
        n_failed,
        segment,
        retrieved
    )

    brief, attempts, error = generate_validated_brief(
        messages,
        subscriber_id,
        risk_band,
        tenure_months,
        n_failed,
        retrieved
    )

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": priority_probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "status": "valid" if brief is not None else "manual_review",
        "attempts": attempts,
        "brief": (
            brief.model_dump()
            if brief is not None
            else None
        ),
        "error": error
    }


# ============================================================
# 10. REQUIRED PUBLIC FUNCTION
# ============================================================

def build_brief(subscriber_id):
    """
    Build a retention brief for the specified subscriber.
    """

    if not BRIEF_CONTEXT:
        raise RuntimeError(
            "Copilot resources have not been initialized. "
            "Run run_task_5() first."
        )

    return _build_brief_with_context(
        subscriber_id,
        BRIEF_CONTEXT["connection"],
        BRIEF_CONTEXT["subscribers"],
        BRIEF_CONTEXT["recharges"],
        BRIEF_CONTEXT["model"],
        BRIEF_CONTEXT["feature_table"],
        BRIEF_CONTEXT["segments"],
        BRIEF_CONTEXT["collection"],
        BRIEF_CONTEXT["priority_data"]
    )


# ============================================================
# 11. RUN TASK 5 FOR ALL 15 PRIORITY SUBSCRIBERS
# ============================================================

def run_task_5():
    """
    Build retention briefs for all subscribers in the
    Part C retention priority list and save JSONL output.
    """

    print("\nTASK 5: RETENTION COPILOT")
    print("=" * 65)

    priority_data = pd.read_csv(PRIORITY_FILE)

    if len(priority_data) != 15:
        raise ValueError(
            "Expected 15 subscribers in retention_priority.csv."
        )

    segments = pd.read_csv(SEGMENTS_FILE)

    model = joblib.load(MODEL_FILE)

    connection = sqlite3.connect(DATABASE_FILE)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges",
            connection
        )

        feature_table = build_recharge_features(
            subscribers,
            recharges,
            start_date=START_DATE,
            end_date=END_DATE,
            as_of_date=AS_OF_DATE
        )

        chunks = load_policy_chunks(
            size=400,
            overlap=60
        )

        client, collection = create_vector_collection(
            chunks,
            "retention_brief_policy"
        )

        # Initialize resources used by build_brief(subscriber_id).

        BRIEF_CONTEXT.update({
            "connection": connection,
            "subscribers": subscribers,
            "recharges": recharges,
            "model": model,
            "feature_table": feature_table,
            "segments": segments,
            "collection": collection,
            "priority_data": priority_data
        })

        mock_llm.reset()
        llm_client.RATE_LIMIT_RECOVERIES = 0

        results = []

        for _, row in priority_data.iterrows():

            subscriber_id = row["subscriber_id"]

            result = build_brief(subscriber_id)

            results.append(result)

            print(
                subscriber_id,
                "|",
                result["risk_band"],
                "|",
                result["status"],
                "| attempts:",
                result["attempts"]
            )

        # Save one JSON object per subscriber.

        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            for result in results:
                file.write(
                    json.dumps(result, ensure_ascii=False)
                    + "\n"
                )

        # Final results.

        results_df = pd.DataFrame(results)

        valid_count = (
            results_df["status"] == "valid"
        ).sum()

        manual_review_count = (
            results_df["status"] == "manual_review"
        ).sum()

        print("\nRETENTION BRIEF RESULTS")
        print("=" * 65)

        print("Total subscribers:", len(results_df))
        print("Valid briefs:", valid_count)
        print("Manual review:", manual_review_count)

        print("\nRISK BAND COUNTS")
        print(
            results_df["risk_band"]
            .value_counts()
            .to_string()
        )

        print("\nRECOMMENDED ACTION COUNTS")

        valid_briefs = results_df[
            results_df["status"] == "valid"
        ]

        action_counts = valid_briefs["brief"].apply(
            lambda brief: brief["recommended_action"]
        ).value_counts()

        print(action_counts.to_string())

        print("\nPOLICY SOURCE COUNTS")

        source_counts = valid_briefs["brief"].apply(
            lambda brief: brief["policy_source"]
        ).value_counts()

        print(source_counts.to_string())

        print("\nAPI STATISTICS")

        print(
            "Recovered rate limits:",
            llm_client.RATE_LIMIT_RECOVERIES
        )

        print(
            "Total mock API calls:",
            mock_llm._state["calls"]
        )

        print("\nSAVED:", OUTPUT_FILE)
        print("TASK 5 EXECUTION FINISHED")

    finally:
        connection.close()
        BRIEF_CONTEXT.clear()


# ============================================================
# 12. RUN
# ============================================================

if __name__ == "__main__":
    run_task_5()
# Tata Play Subscriber Retention & Support Copilot

## Overview

This project explores how data analysis, machine learning, and language-model-based workflows can be used to understand subscriber behaviour, predict churn, estimate revenue at risk, and support customer retention.

The project uses subscriber, recharge, ticket, and policy data to build a workflow covering data preparation, churn prediction, subscriber segmentation, policy retrieval, and retention recommendations.

The implementation is organised into four main areas:

1. Data cleaning, database creation, and SQL analysis.
2. Churn prediction and model evaluation.
3. Subscriber segmentation, recharge prediction, and revenue at risk.
4. Customer support ticket processing, policy retrieval, and retention briefs.

The project uses the supplied synthetic datasets and the provided offline mock LLM API.

Developed as part of an AI/ML capstone project at IIT Patna.

## Reproduce

Requirements

- Python 3.12
- SQLite 3.25 or newer
- Git

The project uses the following libraries:

- pandas
- numpy
- scikit-learn
- joblib
- pydantic
- langchain-core
- chromadb
- requests

The exact package versions used are recorded in "requirements.txt".

The Part D policy retrieval workflow uses ChromaDB's built-in "ONNXMiniLM_L6_V2" embedding function. Its model files may need to be downloaded the first time it is used. No API key or paid service is required for the mock LLM workflows.

Installation

Create and activate a virtual environment:

python -m venv .venv

For Windows PowerShell:

.venv\Scripts\Activate.ps1

Install the dependencies:

pip install -r requirements.txt

Execution order

Run the following commands from the project root directory.

Data preparation and SQL analysis

python generate_data.py
python audit_data.py
python clean_data.py
python clean_recharges.py
python create_database.py
python run_queries.py

Churn prediction

python build_modeling_data.py
python leakage_experiment.py
python preprocessing.py
python baseline_models.py
python tune_models.py
python cost_threshold_evaluation.py
python explain_and_save_model.py

Subscriber segmentation and revenue at risk

python clustering_analysis.py
python segment_profiling.py
python new_subscriber_assignment.py
python create_segments.py
python correlation_analysis.py
python regression_models.py
python revenue_at_risk.py

Customer support and retention copilot

python ticket_classification.py
python ticket_extraction.py
python policy_rag.py
python copilot.py

"llm_client.py" provides the API client used by the Part D workflows.

The scripts generate their datasets, models, and evaluation results in the "data/" and "outputs/" directories.

Important: Run the scripts in the order shown because later stages depend on outputs created by earlier stages. Running "generate_data.py" regenerates the supplied synthetic raw datasets.

## Part A – Data Preparation and SQL Analysis

Data audit

The initial audit was performed on the supplied subscriber and recharge datasets.

Subscribers

- Original records: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Invalid ages outside the 10â€“100 range: 6
- Missing age values: 99
- Missing payment mode values: 116
- Missing next-cycle recharge values: 516
- Distinct raw city spellings: 22
- Distinct raw auto-renew spellings: 6

Recharges

- Original records: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Non-numeric recharge amounts: 366
- Records referencing unknown subscriber IDs: 10

Data cleaning

The subscriber cleaning process removed exact duplicates, standardised city names and auto-renew values, and converted invalid ages into missing values.

Missing values were not imputed during this cleaning stage.

Final cleaned subscriber records: 2,400.

The cleaned subscriber dataset contains:

Field| Count
Churned subscribers| 514
Non-churned subscribers| 1,886

The resulting churn rate was 21.42%.

The recharge cleaning process removed duplicate records and rows referencing unknown subscribers. It standardised recharge statuses, converted recharge amounts to numeric values, and rebuilt invalid amounts using the corresponding subscriber's monthly recharge amount.

Final cleaned recharge records: 12,985.

A total of 364 recharge amounts were rebuilt.

Recharge status counts:

Status| Records
Success| 11,442
Failed| 1,422
Pending| 121

Total successful recharge amount: â‚¹6,457,573.

SQLite database

The cleaned datasets were stored in "data/tataplay.db".

The database contains three tables:

- subscribers â€“ 2,400 records
- recharges â€“ 12,985 records
- plans â€“ 6 records

SQL analysis

Four SQL queries were implemented:

1. Revenue by plan using successful recharge records, including total revenue, average recharge amount, and subscriber count.
2. Subscribers who never successfully recharged using a LEFT JOIN.
3. City-wise subscriber ranking using RANK, DENSE_RANK, and ROW_NUMBER.
4. Running recharge total for subscriber TP00010 using a window function.

Revenue by plan

Plan| Total Revenue (â‚¹)| Average Recharge (â‚¹)| Subscribers
Premium| 1,471,199| 860.35| 339
Standard| 1,323,622| 492.60| 559
Standard HD| 1,283,471| 645.61| 407
Premium Plus| 1,262,398| 1,075.30| 228
Basic| 782,554| 326.61| 493
Basic Lite| 334,329| 224.83| 298

A total of 76 subscribers had never successfully recharged. Of these, 68 had zero months of tenure.

The city-wise ranking showed the highest-ranked cities using the three ranking functions. ROW_NUMBER used subscriber ID as a tie-breaker.

For subscriber TP00010, five recharge records were found. The running totals were â‚¹498, â‚¹996, â‚¹1,494, â‚¹1,992, and â‚¹2,490.

## Part B – Churn Prediction You Can Trust

Problem definition

The objective is to predict which subscribers are likely to churn in April 2026 using information available up to 31 March 2026.

The target variable is "churned", a binary classification target.

The cost assumptions used were:

- False Negative: â‚¹1,200, representing a missed churner.
- False Positive: â‚¹300, representing an unnecessary retention offer.

The cleaned subscriber dataset contained 514 churned subscribers out of 2,400, giving a churn rate of 21.42%.

Modelling dataset and features

The modelling table contains 12 numerical features and 4 categorical features.

Numerical features:

- tenure_months
- age
- add_on_count
- monthly_recharge_inr
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d
- n_success_6m
- n_failed_6m
- recency_days

Categorical features:

- city
- plan_id
- payment_mode
- auto_renew

Recharge features were calculated using the six-month period from 1 October 2025 to 31 March 2026.

The modelling data was split using stratification and random_state=42.

Dataset| Records| Churned
Training| 1,440| 308
Validation| 480| 103
Testing| 480| 103

The training data was used to fit models, the validation data was used for model and threshold selection, and the test data was reserved for final evaluation.

Data leakage experiment

Two Random Forest models were compared using the same imputation approach.

The first included the leakage-prone columns "closure_request_logged" and "next_cycle_recharge_inr". The second excluded them.

Model| Accuracy| F1 Score
With leakage| 0.983| 0.961
Without leakage| 0.823| 0.514

The unusually high result from the model with leakage demonstrates why these columns should not be used for a deployable churn prediction model. They contain information that would not be appropriate to use for the intended prediction.

Preprocessing

A ColumnTransformer was used for preprocessing.

Numerical features were processed using median imputation and StandardScaler.

Categorical features were processed using most-frequent-value imputation and OneHotEncoder with "handle_unknown="ignore"".

The preprocessing pipeline was fitted using training data only.

The transformed dataset contained 31 features.

The training median for age was 38.0. The training tenure scaler mean was 22.65 months, compared with 22.46 months for the full dataset.

No missing values remained after transformation.

Baseline models and overfitting

The following models were compared on validation data:

Model| Accuracy| Precision| Recall| F1 Score
Majority classifier| 0.785| â€“| â€“| 0.000
Logistic Regression| 0.833| 0.646| 0.495| 0.560
Decision Tree| â€“| â€“| â€“| 0.459
Random Forest| â€“| â€“| â€“| 0.514

The unrestricted Decision Tree and Random Forest achieved training accuracy of 1.0, while their validation F1 scores were much lower. This indicates overfitting.

Decision Tree depth was tested from 1 to 10.

Maximum Depth| Training Accuracy| Validation F1
1| 0.815| 0.434
2| 0.832| 0.413
3| 0.839| 0.408
4| 0.844| 0.422
5| 0.863| 0.529
6| 0.883| 0.545
7| 0.908| 0.488
8| 0.924| 0.489
9| 0.944| 0.468
10| 0.957| 0.440

Depth 6 produced the highest validation F1 score in this experiment. Increasing tree depth beyond this point increased training accuracy but did not improve validation performance.

Hyperparameter tuning

StratifiedKFold with five folds, shuffling, and random_state=42 was used with GridSearchCV and F1 scoring.

Logistic Regression tested C values:

"[0.01, 0.1, 1, 10, 100]"

The best value was C=100.

- Mean CV F1: 0.507
- Standard deviation: 0.035

Random Forest tested:

- n_estimators: 50, 100, 150
- max_depth: 3, 4, 5, 6, 8
- max_features: 3, 4, 5

This resulted in 45 parameter combinations and 225 cross-validation fits.

The selected parameters were:

- n_estimators=100
- max_depth=8
- max_features=5

Results:

- Mean CV F1: 0.439
- Standard deviation: 0.061

Logistic Regression showed more consistent cross-validation results because its standard deviation was lower.

Cost-based threshold selection

Thresholds from 0.10 to 0.90, in increments of 0.05, were evaluated on validation data.

The cost function was:

"Total Cost = (False Negatives Ã— â‚¹1,200) + (False Positives Ã— â‚¹300)"

Model| Selected Threshold| Validation Cost
Logistic Regression| 0.20| â‚¹56,400
Random Forest| 0.30| â‚¹53,100

The Random Forest was selected because it achieved the lower validation cost.

Final test evaluation

The selected models were evaluated on the test dataset.

Logistic Regression

Metric| Result
TN| 275
FP| 102
FN| 17
TP| 86
Precision| 0.457
Recall| 0.835
F1 Score| 0.591
Cost| â‚¹51,000

Random Forest

Metric| Result
TN| 310
FP| 67
FN| 29
TP| 74
Precision| 0.525
Recall| 0.718
F1 Score| 0.607
Cost| â‚¹54,900

For comparison:

- Taking no retention action would cost â‚¹123,600.
- Offering retention to everyone would cost â‚¹113,100.

The Random Forest was retained because its validation cost was lower. Its test cost was higher than Logistic Regression's, but the model met the specified selection criteria:

- Cost below â‚¹74,160.
- Recall above 0.55.
- F1 score above 0.50.

This illustrates the importance of selecting a model using validation results rather than choosing one based only on test performance.

Model interpretation and saved outputs

The five most important Random Forest features were:

Feature| Importance
support_calls_90d| 0.196122
recency_days| 0.090646
tenure_months| 0.081846
n_success_6m| 0.078591
hd_hours_per_week| 0.066802

The Logistic Regression coefficients included:

- support_calls_90d: +1.075
- tenure_months: -0.511
- n_failed_6m: +0.211

These values describe model associations and should not be interpreted as proof of causation.

The selected pipeline was saved as "outputs/churn_model.joblib".

The saved model was reloaded and its predictions were checked for consistency.

Test predictions were saved in "outputs/test_scores.csv", containing 480 records with:

- subscriber_id
- churn_probability
- churned

## Part C – Subscriber Segmentation and Revenue at Risk

K-Means clustering

K-Means was applied to all 2,400 subscribers using:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

The features were standardised using StandardScaler.

K-Means was tested for K values from 2 to 8 using n_init=10 and random_state=42.

K| Inertia| Silhouette Score
2| 3728.22| 0.420
3| 2812.96| 0.346
4| 2193.93| 0.340
5| 1781.09| 0.343
6| 1502.48| 0.344
7| 1292.83| 0.336
8| 1191.41| 0.336

K=2 produced the highest silhouette score, while inertia continued decreasing as K increased. K=4 was selected from the required business-choice range of K=3, 4, and 5, considering the balance between cluster separation, the elbow pattern, and useful subscriber groups.

Segment profiling

The four segments were profiled using subscriber count, average tenure, average viewing hours, average recharge, and churn rate.

Segment| Subscribers| Average Tenure| Average Viewing Hours| Average Recharge (â‚¹)| Churn Rate
Casual Viewers| 593| 23.58| 7.08| 301.33| 22.43%
Regular Subscribers| 543| 34.16| 22.24| 559.73| 13.44%
Premium Engaged Subscribers| 480| 34.20| 33.64| 942.32| 10.62%
At-Risk| 784| 6.32| 14.85| 513.51| 32.78%

Premium Engaged Subscribers had the highest average recharge, while the At-Risk segment had the highest churn rate.

The segment names and suggested actions were:

- Casual Viewers: Encourage engagement through relevant content recommendations.
- Regular Subscribers: Maintain satisfaction and continued subscriptions.
- Premium Engaged Subscribers: Prioritise loyalty and premium retention.
- At-Risk: Prioritise retention outreach.

A new subscriber with four months of tenure, 15 weekly viewing hours, and a monthly recharge of â‚¹520 was assigned to the At-Risk segment.

The nearest-centroid distance was approximately 0.1529, and the manual nearest-centroid assignment agreed with "kmeans.predict()".

The final segment assignments were saved in "outputs/segments.csv", containing 2,400 records.

Correlation analysis

A correlation matrix was calculated for the four viewing-related features.

Pairs with absolute correlation greater than 0.9 were:

Feature Pair| Correlation
hours_watched_per_week and hd_hours_per_week| 0.979
hours_watched_per_week and sports_hours_per_week| 0.947
hours_watched_per_week and channels_watched| 0.938
hd_hours_per_week and sports_hours_per_week| 0.927
hd_hours_per_week and channels_watched| 0.921

The correlation between sports_hours_per_week and channels_watched was 0.891, so it was below the specified 0.9 threshold.

The high correlations indicate that some viewing features contain overlapping information.

Recharge prediction

Recharge prediction was performed using non-churned subscribers only, with "next_cycle_recharge_inr" as the target.

There were 1,886 non-churned subscribers.

The data was split into:

- Training: 1,508
- Testing: 378

The seven specified features were used to compare:

- Linear Regression
- Ridge Regression
- Lasso Regression

All models used StandardScaler in a pipeline.

Ridge and Lasso were tuned using five-fold GridSearchCV with RÂ² scoring and the specified alpha values.

Model| Best Alpha| Mean CV RÂ²| Test RÂ²| Test MAE| Test RMSE
Linear Regression| â€“| â€“| 0.993| 20.16| 24.70
Ridge| 0.01| 0.9941| 0.993| 20.16| 24.70
Lasso| 0.1| 0.9941| 0.9931| 20.11| 24.65

Lasso set the coefficients of the following features to exactly zero:

- tenure_months
- hours_watched_per_week
- channels_watched

This shows how Lasso can remove some features when correlated variables provide overlapping information.

Coefficient stability

Five random 80% subsamples of the training data were used to compare coefficient stability between Linear Regression and Ridge Regression with alpha=30.

The population standard deviation of the standardised coefficient for "hours_watched_per_week" was:

Model| Coefficient Standard Deviation
Linear Regression| 1.9451
Ridge Regression| 0.8955

Ridge Regression produced a more stable coefficient in this experiment. This is useful when interpreting individual coefficients in the presence of correlated features.

Revenue at risk

The best Ridge model was used to predict next-cycle recharge values for the 480 test subscribers, including churned subscribers.

Revenue at risk was calculated as:

"Revenue at Risk = Churn Probability Ã— Predicted Next Recharge"

The top 15 subscribers were saved in "outputs/retention_priority.csv".

Results:

- Subscribers prioritised: 15
- Total estimated revenue at risk: â‚¹8,716.53
- Subscribers who actually churned among the 15: 12

The priority list is illustrative because it uses test-set subscribers whose actual outcomes are already available.

## Part D – AI-Powered Support and Retention Copilot

LLM API client

The API client was implemented in "llm_client.py".

It uses the supplied "mock_llm.py" API by default and sends the required model, messages, temperature, and max_tokens fields.

The client includes:

- Authorization and Content-Type headers.
- HTTP status checking.
- Retry handling for HTTP 429 responses.
- Exponential backoff delays of 0.05, 0.10, and 0.20 seconds.
- Clear errors for non-retryable HTTP errors.
- A warning when the model response ends because of the token limit.

The client was tested for:

- Missing authorization returning HTTP 401.
- An incorrect URL returning HTTP 404.
- Token-limit handling using max_tokens=3.
- Conversation memory using a two-message history.
- Rate-limit recovery.

In the 30-call rate-limit test, all 30 calls succeeded after retry handling, with exactly 3 recovered rate limits and 33 total mock API posts.

The memory test returned:

- Without previous conversation: "I do not know your name."
- After the user introduced themselves as Asha: "Your name is Asha."

No live model or paid API was required for the project evaluation.

Ticket classification

There were 150 supplied tickets. Four unreadable tickets containing "..." were excluded, leaving 146 readable tickets.

Three prompt approaches were evaluated:

1. Weak prompt.
2. Strong zero-shot prompt.
3. Few-shot prompt using the supplied examples.

LangChain's ChatPromptTemplate and StrOutputParser were used to build the classification chain.

Approach| Valid Predictions| Correct Predictions| Accuracy
Weak prompt| 0| 0| 0%
Strong zero-shot| 146| 123| 84.25%
Few-shot| 146| 142| 97.26%

The few-shot approach achieved the highest accuracy.

Four few-shot predictions were incorrect. They involved overlapping customer intents, negation, or competing keywords. This suggests that prompts should distinguish the customer's primary request and account for explicit negation.

Chain-of-thought reasoning may help with complicated tickets involving multiple issues, but it was not necessary for this four-label classification task when clear instructions and examples were available.

Results were saved in "outputs/ticket_classification.csv".

Structured ticket extraction

A Pydantic "TicketRecord" model was created with:

- subscriber_id: optional string
- category: one of billing, signal, plan_change, cancellation, or other
- urgency: integer from 1 to 5
- wants_refund: boolean

Validation tests demonstrated that a string urgency value of ""3"" is converted to integer 3, while urgency 9 and category ""refund"" raise validation errors.

A PydanticOutputParser was used with a LangChain prompt chain. Failed responses were retried up to two times using the validation error as feedback.

All 150 supplied tickets were processed.

Result| Count
Valid on first attempt| 118
Valid after one retry| 28
Manual review| 4
Total| 150

There were 32 first-attempt failures:

- 16 invalid JSON responses: 12 chatty prose responses and 4 unreadable tickets.
- 16 valid JSON responses with schema errors: 6 invalid urgency values and 10 invalid categories.

Among the 146 valid extracted records:

- wants_refund was true for 31 tickets.
- subscriber_id was missing for 75 tickets.

The four tickets that could not be processed successfully after retries were marked for manual review.

Results were saved in "outputs/ticket_extractions.jsonl".

Policy retrieval and RAG

The five supplied policy files were split into overlapping text chunks using a chunk size of 400 and overlap of 60.

The resulting collection contained 13 chunks:

Policy File| Chunks
cancellation| 2
plan_change| 3
recharge_refund| 3
retention_offers| 3
technical_support| 2
Total| 13

ChromaDB was configured to use cosine distance and the built-in ONNX MiniLM L6 V2 embedding function.

The retrieval function returns the source file, similarity score, and retrieved text.

Retrieval evaluation

The system was evaluated using 16 questions from "policy_eval.csv":

- 12 answerable questions.
- 4 unanswerable questions.

A keyword-based baseline was also implemented using the specified word extraction and stop-word removal method.

Evaluation| Result
RAG top-1 correct| 12/12
RAG top-3 correct| 12/12
Keyword baseline top-1 correct| 9/12

For the 12 answerable questions, top-1 similarity ranged from approximately 0.3340 to 0.6366.

The four unanswerable question similarities were approximately:

- 0.0694
- -0.0466
- 0.2954
- 0.3037

The selected similarity threshold was approximately 0.31885.

The highest unanswerable similarity was approximately 0.3037, while the lowest answerable similarity was approximately 0.3340. The separation margin was therefore relatively small.

Grounded and ungrounded answers

The grounded prompt instructed the model to answer using only the retrieved policy context.

The ungrounded prompt was evaluated separately without the retrieval context restrictions.

Results:

- Grounded answers contained the expected facts for all 12 answerable questions.
- All 4 unanswerable questions received the required fallback response:

"I don't have enough information to answer that."

- The ungrounded prompt returned the same confident invented answer for all 16 questions.

This demonstrates why retrieval context and an explicit fallback are important when answering policy questions.

Chunk-size experiment

The policy files were also processed using a chunk size of 200 and overlap of 30.

Measurement| 400/60 Chunks| 200/30 Chunks
Total chunks| 13| 25
Expected facts retrieved in top 3| 12/12| 11/12
Grounded answers containing expected facts| 12/12| 8/12

The smaller chunks increased the number of stored chunks but reduced the amount of useful context available for some questions.

The RAG evaluation results were saved in "outputs/rag_eval.csv".

Retention Copilot

The final workflow is implemented in "copilot.py".

It processes the 15 subscribers in "outputs/retention_priority.csv".

For each subscriber, the workflow:

1. Retrieves tenure and failed recharge information from the SQLite database.
2. Uses the shared feature-building function from "features.py" to prepare churn model inputs.
3. Loads the saved churn model and checks the predicted probability against the priority list.
4. Assigns a risk band.
5. Retrieves the three most relevant retention policy chunks.
6. Sends subscriber facts and policy context to the mock LLM.
7. Validates the returned brief using Pydantic.
8. Checks subscriber ID, risk band, policy source, and recommended action against the required rules.

Risk bands are assigned as follows:

- High: churn probability greater than or equal to 0.40.
- Medium: churn probability greater than or equal to 0.20 and below 0.40.
- Low: churn probability below 0.20.

The retention actions follow the supplied policy:

- High risk with at least three failed recharges: auto-renew setup call and seven-day grace extension.
- Other High-risk subscribers with at least 12 months of tenure: 15% discount on the next three recharges.
- Other High-risk subscribers: free add-on pack for two months.
- Medium- and Low-risk subscribers: no offer.

Final copilot results

Result| Count
Subscribers processed| 15
Valid briefs| 15
Manual review| 0
High risk| 14
Medium risk| 1
Low risk| 0

Recommended actions:

Recommended Action| Count
Free add-on pack| 6
Auto-renew setup call and seven-day grace extension| 4
15% discount on next three recharges| 4
No offer| 1

All 15 briefs used "retention_offers_policy.txt" as their policy source.

The final output was saved in "outputs/retention_briefs.jsonl".

## Limitations and Next Steps

- Synthetic data: The project uses supplied synthetic subscriber and recharge data. Results may differ from real customer behaviour.
- Historical time window: Churn prediction uses a defined historical period ending on 31 March 2026. Future subscriber behaviour may change.
- Mock LLM: The ticket, extraction, RAG, and copilot workflows were evaluated using the supplied deterministic mock API. Results with a real language model may differ.
- Revenue-at-risk interpretation: The priority list uses test-set subscribers and their known outcomes. It is an illustrative analysis rather than a forward-looking production forecast.
- Retrieval threshold: The similarity gap between answerable and unanswerable questions is relatively small. Questions close to the threshold may require additional evaluation.
- Manual review: Four unreadable tickets could not be successfully extracted and were marked for manual review.

Possible next steps include testing the workflows on real, appropriately authorised subscriber data, evaluating the models on newer data, and reviewing uncertain support tickets before taking customer-facing action.

The project demonstrates how data analysis, machine learning, policy retrieval, and structured LLM workflows can be combined to support subscriber retention and customer service decisions.


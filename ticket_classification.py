import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm
import llm_client


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

# Remove the four unreadable tickets.
tickets = tickets[tickets["text"].str.strip() != "..."].copy()

ALLOWED_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

print("READABLE TICKETS:", len(tickets))
print("FEW-SHOT EXAMPLES:", len(examples))


# --------------------------------------------------
# 2. SYSTEM PROMPTS
# --------------------------------------------------

weak_system = "TICKET CLASSIFIER. Classify the ticket."

strong_system = """
TICKET CLASSIFIER

Role: You are a customer-support ticket classification assistant.

Task: Classify the customer's ticket into exactly one of these four categories:

billing
signal
plan_change
cancellation

Respond with only the label.

Do not explain your answer.
Do not create new labels.
Use only one of the four allowed labels.
"""

# Construct the few-shot examples in the exact format
# recognised by the supplied mock_llm.py.
example_text = "\n\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

few_shot_system = strong_system + "\n\nExamples:\n\n" + example_text


# --------------------------------------------------
# 3. FUNCTION TO CALL THE MODEL
# --------------------------------------------------

def invoke_llm(prompt_value):
    """
    Convert LangChain messages into API messages,
    call the configured language-model client,
    and return the generated response text.
    """
    messages = []

    for message in prompt_value.to_messages():
        role_mapping = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=100)


# --------------------------------------------------
# 4. BUILD CLASSIFICATION CHAIN
# --------------------------------------------------

def build_classifier(system_prompt):
    """
    Build a LangChain classification chain using
    ChatPromptTemplate, the API function and StrOutputParser.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | invoke_llm | StrOutputParser()


# --------------------------------------------------
# 5. RUN EACH CLASSIFIER
# --------------------------------------------------

def run_classifier(system_prompt, classifier_name):
    """
    Classify every readable ticket and calculate valid labels,
    accuracy and recovered rate-limit responses.
    """
    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    chain = build_classifier(system_prompt)

    predictions = []

    for ticket in tickets["text"]:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())

    valid_count = sum(
        prediction in ALLOWED_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets)

    recovered_limits = llm_client.RATE_LIMIT_RECOVERIES

    print(f"\n{classifier_name.upper()} RESULTS")
    print("-" * 45)
    print("Valid labels:", valid_count)
    print("Correct predictions:", correct_count)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("Recovered rate limits:", recovered_limits)
    print("Total mock API calls:", mock_llm._state["calls"])

    return predictions


# --------------------------------------------------
# 6. EXECUTE ALL THREE PROMPTS
# --------------------------------------------------

weak_predictions = run_classifier(
    weak_system,
    "Weak prompt"
)

zero_shot_predictions = run_classifier(
    strong_system,
    "Strong zero-shot prompt"
)

few_shot_predictions = run_classifier(
    few_shot_system,
    "Few-shot prompt"
)


# --------------------------------------------------
# 7. SAVE CLASSIFICATION RESULTS
# --------------------------------------------------

classification_results = pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "true_category": tickets["true_category"],
    "zero_shot": zero_shot_predictions,
    "few_shot": few_shot_predictions
})

classification_results.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nCLASSIFICATION FILE SAVED")
print("Rows:", len(classification_results))
print(
    "Columns:",
    classification_results.columns.tolist()
)


# --------------------------------------------------
# 8. IDENTIFY FEW-SHOT MISCLASSIFICATIONS
# --------------------------------------------------

wrong_tickets = classification_results[
    classification_results["few_shot"]
    != classification_results["true_category"]
]

print("\nFEW-SHOT MISCLASSIFICATIONS")
print("-" * 45)
print("Number of incorrect tickets:", len(wrong_tickets))

for _, row in wrong_tickets.iterrows():
    print("\nTicket ID:", row["ticket_id"])
    print("Actual:", row["true_category"])
    print("Predicted:", row["few_shot"])

print("\nTASK 2 COMPLETED")
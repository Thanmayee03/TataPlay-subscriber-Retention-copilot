import json
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client

from llm_client import call_llm


# ============================================================
# 1. PYDANTIC MODEL
# ============================================================

class TicketRecord(BaseModel):
    """
    Validate the structured information extracted from a support ticket.
    """
    subscriber_id: Optional[str]
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ============================================================
# 2. MANUAL PYDANTIC VALIDATION DEMONSTRATIONS
# ============================================================

def demonstrate_validation():
    """
    Demonstrate valid type conversion and two invalid Pydantic records.
    """
    print("\nMANUAL PYDANTIC VALIDATION")
    print("=" * 55)

    # Demonstration 1: String urgency converts to integer.
    valid_data = {
        "subscriber_id": "TP01234",
        "category": "billing",
        "urgency": "3",
        "wants_refund": True
    }

    valid_record = TicketRecord.model_validate(valid_data)

    print("\n1. Valid record with string urgency")
    print("Original urgency:", valid_data["urgency"])
    print("Converted urgency:", valid_record.urgency)
    print("Converted type:", type(valid_record.urgency).__name__)

    # Demonstration 2: Urgency outside allowed range.
    invalid_urgency = {
        "subscriber_id": "TP01234",
        "category": "billing",
        "urgency": 9,
        "wants_refund": True
    }

    print("\n2. Invalid urgency = 9")

    try:
        TicketRecord.model_validate(invalid_urgency)
    except ValidationError as error:
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])

    # Demonstration 3: Invalid category.
    invalid_category = {
        "subscriber_id": "TP01234",
        "category": "refund",
        "urgency": 3,
        "wants_refund": True
    }

    print("\n3. Invalid category = refund")

    try:
        TicketRecord.model_validate(invalid_category)
    except ValidationError as error:
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])


# ============================================================
# 3. LOAD TICKET DATA
# ============================================================

tickets = pd.read_csv("data/raw/tickets.csv")

print("\nTICKET DATA")
print("=" * 55)
print("Total tickets:", len(tickets))


# ============================================================
# 4. BUILD PYDANTIC OUTPUT PARSER
# ============================================================

parser = PydanticOutputParser(pydantic_object=TicketRecord)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the required information from the support ticket.\n"
        "Return a structured record following these instructions:\n"
        "{format_instructions}"
    ),
    (
        "human",
        "{ticket}"
    )
]).partial(
    format_instructions=parser.get_format_instructions()
)


# ============================================================
# 5. FUNCTION TO CALL THE MODEL
# ============================================================

def make_llm_function(retry_history):
    """
    Create a function that converts LangChain messages into API messages
    and appends previous failed responses and validation errors on retries.
    """

    def invoke_llm(prompt_value):
        """
        Send the prompt and retry history to the language-model client.
        """
        messages = []

        role_mapping = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        for message in prompt_value.to_messages():
            messages.append({
                "role": role_mapping[message.type],
                "content": message.content
            })

        messages.extend(retry_history)

        return call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

    return invoke_llm


# ============================================================
# 6. PROCESS ONE TICKET WITH RETRIES
# ============================================================

def process_ticket(ticket_text):
    """
    Extract and validate one ticket, retrying parser failures
    up to two times before returning manual_review.
    """

    retry_history = []

    llm_function = make_llm_function(retry_history)

    chain = prompt | llm_function | parser

    first_failure_type = None

    for attempt in range(1, 4):

        try:
            record = chain.invoke({
                "ticket": ticket_text
            })

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record,
                "first_failure_type": first_failure_type
            }

        except OutputParserException as error:

            # Preserve the first-attempt failure type.
            if attempt == 1:
                first_failure_type = (
                    "not_valid_json"
                    if error.llm_output is not None
                    and not error.llm_output.strip().startswith("{")
                    else "schema_error"
                )

            # Do not retry after the second retry.
            if attempt == 3:
                break

            bad_reply = error.llm_output or ""

            retry_history.append({
                "role": "assistant",
                "content": bad_reply
            })

            retry_history.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                )
            })

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None,
        "first_failure_type": first_failure_type
    }


# ============================================================
# 7. RUN EXTRACTION FOR ALL 150 TICKETS
# ============================================================

def run_extraction():
    """
    Process all tickets in file order, count outcomes and save
    one JSONL record for every ticket.
    """

    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    results = []

    first_failure_types = {
        "not_valid_json": 0,
        "schema_error": 0
    }

    for index, row in tickets.iterrows():

        result = process_ticket(str(row["text"]))

        if result["first_failure_type"] is not None:
            first_failure_types[
                result["first_failure_type"]
            ] += 1

        output_record = {
            "ticket_id": row["ticket_id"],
            "status": result["status"],
            "attempts": result["attempts"],
            "record": (
                result["record"].model_dump()
                if result["record"] is not None
                else None
            )
        }

        results.append(output_record)

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{len(tickets)} tickets"
            )

    # --------------------------------------------------------
    # SAVE JSONL OUTPUT
    # --------------------------------------------------------

    output_path = "outputs/ticket_extractions.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # --------------------------------------------------------
    # CALCULATE OUTCOME COUNTS
    # --------------------------------------------------------

    valid_first_attempt = sum(
        item["status"] == "valid" and item["attempts"] == 1
        for item in results
    )

    valid_after_retry = sum(
        item["status"] == "valid" and item["attempts"] > 1
        for item in results
    )

    manual_review = sum(
        item["status"] == "manual_review"
        for item in results
    )

    valid_records = [
        item["record"]
        for item in results
        if item["record"] is not None
    ]

    refund_count = sum(
        record["wants_refund"] is True
        for record in valid_records
    )

    null_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nEXTRACTION RESULTS")
    print("=" * 55)

    print("Total tickets:", len(results))
    print("Valid on first attempt:", valid_first_attempt)
    print("Valid after retry:", valid_after_retry)
    print("Manual review:", manual_review)

    print("\nFIRST-ATTEMPT FAILURE TYPES")
    print("Not valid JSON:", first_failure_types["not_valid_json"])
    print("Schema errors:", first_failure_types["schema_error"])

    print("\nVALID RECORD STATISTICS")
    print("Valid records:", len(valid_records))
    print("Wants refund = True:", refund_count)
    print("Null subscriber IDs:", null_subscriber_count)

    print("\nAPI STATISTICS")
    print(
        "Recovered rate limits:",
        llm_client.RATE_LIMIT_RECOVERIES
    )
    print("Total mock API calls:", mock_llm._state["calls"])

    print("\nOUTPUT VERIFICATION")
    print("File:", output_path)
    print("JSONL records:", len(results))

    print("\nTASK 3 COMPLETED")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    demonstrate_validation()

    run_extraction()
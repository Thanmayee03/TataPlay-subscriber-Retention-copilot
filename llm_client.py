import os
import time
import warnings
import requests
import mock_llm


BASE_DELAY = 0.05
RATE_LIMIT_RECOVERIES = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the configured mock or live language-model API.

    Retry HTTP 429 responses up to three times using exponential backoff.
    Return assistant response text on success and raise an error otherwise.
    """
    global RATE_LIMIT_RECOVERIES

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        url = os.getenv("LLM_URL", mock_llm.URL)
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise RuntimeError(
                "Live mode requires the LLM_API_KEY environment variable."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        post_function = requests.post

    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer mock-token",
            "Content-Type": "application/json"
        }
        post_function = mock_llm.post

    for retry_number in range(4):
        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            if retry_number > 0:
                RATE_LIMIT_RECOVERIES += 1

            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The response reached the maximum token limit.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError(
                    "HTTP 429 continued after three retries."
                )

            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue

        raise RuntimeError(
            f"LLM request failed with HTTP {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
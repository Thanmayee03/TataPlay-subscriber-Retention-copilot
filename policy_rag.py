import os
import re
import pandas as pd
import chromadb
import mock_llm
import llm_client

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from llm_client import call_llm


# ============================================================
# 1. CONFIGURATION
# ============================================================

POLICY_DIR = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"
OUTPUT_FILE = "outputs/rag_eval.csv"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

FALLBACK = "I don't have enough information to answer that."


# ============================================================
# 2. TEXT CHUNKING
# ============================================================

def chunk_text(text, size=400, overlap=60):
    """
    Divide policy text into overlapping chunks using the
    specified chunk size and overlap.
    """
    chunks = []
    start = 0
    step = size - overlap

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step

    return chunks


# ============================================================
# 3. LOAD POLICY DOCUMENTS AND CREATE CHUNKS
# ============================================================

def load_policy_chunks(size=400, overlap=60):
    """
    Load all five policy documents and create uniquely
    identified chunks with their source filenames.
    """
    all_chunks = []

    for filename in sorted(os.listdir(POLICY_DIR)):

        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join(POLICY_DIR, filename)

        with open(filepath, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap
        )

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "id": f"{filename}::chunk_{index:03d}",
                "source": filename,
                "chunk_index": index,
                "text": chunk
            })

    return all_chunks


# ============================================================
# 4. CREATE CHROMA COLLECTION
# ============================================================

def create_vector_collection(
    chunks,
    collection_name
):
    """
    Create an in-memory Chroma collection using cosine
    distance and the built-in ONNX MiniLM embedding function.
    """

    client = chromadb.Client()

    embedding_function = ONNXMiniLM_L6_V2()

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    collection.add(
        ids=[item["id"] for item in chunks],

        documents=[
            item["text"]
            for item in chunks
        ],

        metadatas=[
            {
                "source": item["source"],
                "chunk_index": item["chunk_index"]
            }
            for item in chunks
        ]
    )

    return client, collection


# ============================================================
# 5. RETRIEVE TOP-K POLICY CHUNKS
# ============================================================

def retrieve(collection, query, k=3):
    """
    Retrieve the top-k most relevant policy chunks and
    convert cosine distance into similarity.
    """

    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):

        retrieved.append({
            "source": metadata["source"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved


# ============================================================
# 6. KEYWORD BASELINE
# ============================================================

def keyword_baseline(question):
    """
    Select the policy document sharing the greatest number
    of non-stop words with the question. Resolve ties
    alphabetically.
    """

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - mock_llm.STOP

    scores = {}

    for filename in sorted(os.listdir(POLICY_DIR)):

        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join(POLICY_DIR, filename)

        with open(filepath, "r", encoding="utf-8") as file:
            text = file.read()

        policy_words = set(
            re.findall(r"[a-z]+", text.lower())
        )

        policy_words -= mock_llm.STOP

        scores[filename] = len(
            question_words & policy_words
        )

    return max(
        sorted(scores),
        key=lambda filename: scores[filename]
    )


# ============================================================
# 7. BUILD GROUNDED MODEL MESSAGES
# ============================================================

def build_grounded_messages(question, retrieved):
    """
    Build the exact context-and-question message structure
    for grounded policy answering.
    """

    context_parts = []

    for item in retrieved:

        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    user_message = (
        "CONTEXT:\n"
        + context
        + "\nQUESTION:\n"
        + question
    )

    return [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the "
                "provided context. If the context does not "
                "contain enough information, respond exactly: "
                + FALLBACK
            )
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


# ============================================================
# 8. GROUNDED ANSWER WITH SIMILARITY THRESHOLD
# ============================================================

def answer(question, collection, threshold):
    """
    Retrieve the three best chunks and answer only when
    the highest similarity meets the configured threshold.
    """

    retrieved = retrieve(
        collection,
        question,
        k=3
    )

    best_similarity = retrieved[0]["similarity"]

    if best_similarity < threshold:
        return FALLBACK, retrieved

    messages = build_grounded_messages(
        question,
        retrieved
    )

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    return response, retrieved


# ============================================================
# 9. UNGROUNDED ANSWER
# ============================================================

def ungrounded_answer(question, retrieved):
    """
    Run the same question with the specified ungrounded
    system prompt and without applying a similarity threshold.
    """

    context_parts = []

    for item in retrieved:

        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    user_message = (
        "CONTEXT:\n"
        + context
        + "\nQUESTION:\n"
        + question
    )

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )


# ============================================================
# 10. EVALUATE RETRIEVAL
# ============================================================

def evaluate_retrieval(eval_data, collection):
    """
    Evaluate top-1 and top-3 retrieval accuracy, similarity
    ranges and keyword-baseline accuracy.
    """

    evaluation = []

    answerable_similarities = []
    unanswerable_similarities = []

    top1_hits = 0
    top3_hits = 0
    keyword_hits = 0

    for _, row in eval_data.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve(
            collection,
            question,
            k=3
        )

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        if pd.notna(expected_file):

            answerable_similarities.append(
                top1_similarity
            )

            if top1_source == expected_file:
                top1_hits += 1

            if expected_file in [
                item["source"]
                for item in retrieved
            ]:
                top3_hits += 1

            baseline_prediction = keyword_baseline(
                question
            )

            if baseline_prediction == expected_file:
                keyword_hits += 1

        else:

            unanswerable_similarities.append(
                top1_similarity
            )

        evaluation.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "retrieved": retrieved
        })

    print("\nRETRIEVAL EVALUATION")
    print("=" * 65)

    print(
        "Answerable questions:",
        len(answerable_similarities)
    )

    print(
        "Unanswerable questions:",
        len(unanswerable_similarities)
    )

    print(
        "Top-1 expected-file hits:",
        top1_hits,
        "/",
        len(answerable_similarities)
    )

    print(
        "Top-3 expected-file hits:",
        top3_hits,
        "/",
        len(answerable_similarities)
    )

    print(
        "Keyword baseline hits:",
        keyword_hits,
        "/",
        len(answerable_similarities)
    )

    print(
        "Answerable top-1 similarity range:",
        min(answerable_similarities),
        "to",
        max(answerable_similarities)
    )

    print("\nUnanswerable top-1 similarities:")

    for value in unanswerable_similarities:
        print(round(value, 4))

    return (
        evaluation,
        answerable_similarities,
        unanswerable_similarities
    )


# ============================================================
# 11. MAIN TASK 4 EXECUTION
# ============================================================

def run_task_4():
    """
    Build the main RAG collection, evaluate retrieval,
    select a similarity threshold, compare grounded and
    ungrounded responses, and test smaller chunks.
    """

    os.makedirs("outputs", exist_ok=True)

    eval_data = pd.read_csv(EVAL_FILE)

    print("\nTASK 4: POLICY RETRIEVAL AND RAG")
    print("=" * 65)

    # --------------------------------------------------------
    # A. CHUNK POLICY DOCUMENTS
    # --------------------------------------------------------

    chunks = load_policy_chunks(
        size=400,
        overlap=60
    )

    print("\nCHUNKING RESULTS")
    print("Chunk size:", CHUNK_SIZE)
    print("Overlap:", CHUNK_OVERLAP)
    print("Total chunks:", len(chunks))

    chunk_counts = {}

    for item in chunks:
        chunk_counts[item["source"]] = (
            chunk_counts.get(item["source"], 0) + 1
        )

    for source, count in sorted(chunk_counts.items()):
        print(source, ":", count)

    # --------------------------------------------------------
    # B. CREATE VECTOR COLLECTION
    # --------------------------------------------------------

    client, collection = create_vector_collection(
        chunks,
        "tataplay_policy_400_60"
    )

    print("\nCHROMA COLLECTION")
    print("Collection count:", collection.count())
    print("Embedding: ONNX MiniLM L6 V2")
    print("Distance: cosine")

    # --------------------------------------------------------
    # C. RETRIEVAL EVALUATION
    # --------------------------------------------------------

    (
        evaluation,
        answerable_similarities,
        unanswerable_similarities
    ) = evaluate_retrieval(
        eval_data,
        collection
    )

    # --------------------------------------------------------
    # D. SELECT SIMILARITY THRESHOLD
    # --------------------------------------------------------

    lowest_answerable = min(
        answerable_similarities
    )

    highest_unanswerable = max(
        unanswerable_similarities
    )

    threshold = (
        lowest_answerable + highest_unanswerable
    ) / 2

    print("\nSIMILARITY THRESHOLD")
    print("Lowest answerable:", lowest_answerable)
    print("Highest unanswerable:", highest_unanswerable)
    print("Selected threshold:", threshold)

    if lowest_answerable > highest_unanswerable:
        print("A separating threshold exists.")
    else:
        print(
            "WARNING: Answerable and unanswerable "
            "similarity ranges overlap."
        )

    # --------------------------------------------------------
    # E. GROUNDED AND UNGROUNDED ANSWERS
    # --------------------------------------------------------

    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    grounded_correct = 0
    unanswerable_fallbacks = 0

    for item in evaluation:

        question = item["question"]
        expected_file = item["expected_file"]

        grounded, retrieved = answer(
            question,
            collection,
            threshold
        )

        ungrounded = ungrounded_answer(
            question,
            retrieved
        )

        item["grounded_answer"] = grounded
        item["ungrounded_answer"] = ungrounded

        if pd.notna(expected_file):

            expected_fact = eval_data.loc[
                eval_data["question"] == question,
                "expected_fact"
            ].iloc[0]

            if str(expected_fact).lower() in grounded.lower():
                grounded_correct += 1

        elif grounded == FALLBACK:

            unanswerable_fallbacks += 1

    print("\nGROUNDED ANSWER EVALUATION")
    print(
        "Expected facts present:",
        grounded_correct,
        "/ 12"
    )

    print(
        "Unanswerable questions given exact fallback:",
        unanswerable_fallbacks,
        "/ 4"
    )

    # --------------------------------------------------------
    # F. SAVE RAG EVALUATION CSV
    # --------------------------------------------------------

    output_rows = []

    for item in evaluation:

        output_rows.append({
            "question": item["question"],
            "expected_file": item["expected_file"],
            "top1_source": item["top1_source"],
            "top1_similarity": item["top1_similarity"],
            "hit_at_3": (
                item["expected_file"] in [
                    result["source"]
                    for result in item["retrieved"]
                ]
                if pd.notna(item["expected_file"])
                else False
            ),
            "grounded_answer": item["grounded_answer"],
            "ungrounded_answer": item["ungrounded_answer"]
        })

    output_df = pd.DataFrame(output_rows)

    output_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSAVED:", OUTPUT_FILE)
    print("Rows:", len(output_df))

    # --------------------------------------------------------
    # G. SMALLER CHUNK EXPERIMENT: 200 / 30
    # --------------------------------------------------------

    print("\nSMALLER CHUNK EXPERIMENT")
    print("=" * 65)

    small_chunks = load_policy_chunks(
        size=200,
        overlap=30
    )

    print("Chunk size: 200")
    print("Overlap: 30")
    print("Total chunks:", len(small_chunks))

    small_client, small_collection = create_vector_collection(
        small_chunks,
        "tataplay_policy_200_30"
    )

    small_top3_fact_hits = 0
    small_grounded_fact_hits = 0

    for _, row in eval_data.iterrows():

        if pd.isna(row["expected_file"]):
            continue

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = str(row["expected_fact"])

        retrieved = retrieve(
            small_collection,
            question,
            k=3
        )

        combined_text = " ".join(
            item["text"]
            for item in retrieved
        )

        if expected_fact.lower() in combined_text.lower():
            small_top3_fact_hits += 1

        small_answer, _ = answer(
            question,
            small_collection,
            threshold
        )

        if expected_fact.lower() in small_answer.lower():
            small_grounded_fact_hits += 1

    print(
        "Expected facts in top 3 chunks:",
        small_top3_fact_hits,
        "/ 12"
    )

    print(
        "Expected facts in grounded answers:",
        small_grounded_fact_hits,
        "/ 12"
    )

    # --------------------------------------------------------
    # H. FINAL API STATISTICS
    # --------------------------------------------------------

    print("\nAPI STATISTICS")
    print(
        "Recovered rate limits:",
        llm_client.RATE_LIMIT_RECOVERIES
    )

    print(
        "Total mock API calls:",
        mock_llm._state["calls"]
    )

    print("\nTASK 4 EXECUTION FINISHED")


# ============================================================
# 12. RUN
# ============================================================

if __name__ == "__main__":
    run_task_4()
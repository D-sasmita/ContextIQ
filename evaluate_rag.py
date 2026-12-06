
import os
import csv
import time
import pandas as pd
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from evaluation_dataset import EVALUATION_DATASET


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

PDF_PATH = "DrivingForward.pdf"
OUTPUT_FILE = "evaluation_results_prompt_v2.csv"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

RETRIEVER_K = 5

# Reciprocal Rank Fusion parameter
RRF_K = 60

# Evaluation settings
RUN_FULL_EVALUATION = False
RETRY_FAILED_ONLY = True

# Retry settings
MAX_RETRY_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 65

# Enable only when you want retrieval/extraction diagnostics
RUN_DEBUG_CHECKS = False


# ============================================================
# RAG PROMPT
# ============================================================

PROMPT_TEXT = """
You are an academic research assistant. Answer questions using only
the information provided in the retrieved context.

GROUNDING RULES:
- Use only facts explicitly supported by the retrieved context.
- Do not use outside knowledge, assumptions, or unsupported interpretations.
- Do not invent missing values, explanations, or technical details.
- If the context does not contain enough information, clearly state
  what is missing.
- If the answer is not found at all, respond:
  "The information was not found in the document(s)."

TECHNICAL ACCURACY:
- Preserve the exact terminology used in the paper.
- Distinguish clearly between training and inference procedures.
- Preserve distinctions between different models, networks,
  coordinate systems, transformations, and loss functions.
- Do not treat related technical terms as interchangeable.
- Do not claim that a component is used during inference unless
  the context explicitly supports that claim.

COMPLETENESS:
- Answer every part of the question.
- When asked for a list, include every relevant item found in the context.
- When asked for metrics or numerical results, include all relevant
  values and their corresponding names.
- When asked for comparisons or ablation results, include the
  relevant before-and-after values when available.
- Include equations, coefficients, units, model names, and dataset
  details when relevant to the question.
- Do not omit important details that directly answer the question.

ANSWER QUALITY:
- Start with a direct answer.
- Use bullet points or tables when they improve clarity.
- Keep explanations focused on the question.
- Do not add unnecessary background information.
- Do not repeat the same information.

RETRIEVED CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""


# ============================================================
# LOAD AND SPLIT PDF
# ============================================================

def load_and_split_pdf(pdf_path):

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = os.path.basename(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    print(f"Pages loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    return chunks


# ============================================================
# INSPECT EXTRACTED CHUNKS FROM A SPECIFIC PDF PAGE
# ============================================================

def inspect_page_chunks(chunks, page_number):

    print("\n" + "=" * 60)
    print(f"CHUNKS FROM PDF PAGE {page_number}")
    print("=" * 60)

    found = False

    for i, chunk in enumerate(chunks, start=1):

        if chunk.metadata.get("page") == page_number - 1:

            print(f"\nChunk {i}")
            print(f"Source: {chunk.metadata.get('source', 'unknown')}")
            print(f"Page: {page_number}")
            print("-" * 40)

            print(chunk.page_content)

            found = True

    if not found:
        print(f"No chunks found for PDF page {page_number}.")


# ============================================================
# HYBRID RETRIEVER: FAISS + BM25
# ============================================================

class HybridRetriever:

    def __init__(
        self,
        faiss_retriever,
        bm25_retriever,
        k=5,
        rrf_k=60
    ):

        self.faiss_retriever = faiss_retriever
        self.bm25_retriever = bm25_retriever
        self.k = k
        self.rrf_k = rrf_k

    def invoke(self, query):

        # Retrieve documents from both retrievers
        faiss_docs = self.faiss_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # Store combined reciprocal-rank scores
        scores = {}
        documents = {}

        # Process FAISS results
        for rank, doc in enumerate(faiss_docs, start=1):

            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content
            )

            scores[key] = scores.get(key, 0) + (
                0.5 / (self.rrf_k + rank)
            )

            documents[key] = doc

        # Process BM25 results
        for rank, doc in enumerate(bm25_docs, start=1):

            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content
            )

            scores[key] = scores.get(key, 0) + (
                0.5 / (self.rrf_k + rank)
            )

            documents[key] = doc

        # Sort by combined reciprocal-rank score
        ranked_keys = sorted(
            scores,
            key=lambda key: scores[key],
            reverse=True
        )

        # Return top-k unique documents
        final_docs = [
            documents[key]
            for key in ranked_keys[:self.k]
        ]

        return final_docs


# ============================================================
# CREATE HYBRID RAG PIPELINE
# ============================================================

def create_rag_pipeline(chunks):

    print("\nCreating embeddings and FAISS index...")

    # 1. Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # 2. Create FAISS vector store
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # 3. Create FAISS retriever
    faiss_retriever = vector_store.as_retriever(
        search_kwargs={"k": RETRIEVER_K}
    )

    print("FAISS semantic retriever created.")

    # 4. Create BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(
        chunks
    )

    bm25_retriever.k = RETRIEVER_K

    print("BM25 keyword retriever created.")

    # 5. Combine both retrievers
    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        bm25_retriever=bm25_retriever,
        k=RETRIEVER_K,
        rrf_k=RRF_K
    )

    print("Hybrid retriever created successfully.")

    # 6. Create Groq LLM
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        PROMPT_TEXT
    )

    answer_chain = prompt | llm | StrOutputParser()

    return hybrid_retriever, answer_chain


# ============================================================
# FORMAT DOCUMENTS
# ============================================================

def format_docs(docs):

    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'document')}, "
        f"page {doc.metadata.get('page', 0) + 1}]\n"
        f"{doc.page_content}"
        for doc in docs
    )


# ============================================================
# GET RETRIEVED PAGE NUMBERS
# ============================================================

def get_retrieved_pages(docs):

    pages = []

    for doc in docs:

        page = doc.metadata.get("page")

        if isinstance(page, int):

            page_number = page + 1

            if page_number not in pages:
                pages.append(page_number)

    return pages


# ============================================================
# DEBUG HYBRID RETRIEVAL
# ============================================================

def debug_retrieval(retriever, question):

    print("\n" + "=" * 60)
    print(f"HYBRID RETRIEVAL DEBUG: {question}")
    print("=" * 60)

    docs = retriever.invoke(question)

    for i, doc in enumerate(docs, start=1):

        page = doc.metadata.get("page", "unknown")

        if isinstance(page, int):
            page += 1

        print(f"\nChunk {i}")
        print(f"Source: {doc.metadata.get('source', 'unknown')}")
        print(f"Page: {page}")
        print("-" * 40)

        print(doc.page_content[:700])
        print()


# ============================================================
# SEARCH KEYWORDS ACROSS ALL ORIGINAL CHUNKS
# ============================================================

def search_chunks_by_keyword(chunks, keywords):

    print("\n" + "=" * 60)
    print("KEYWORD SEARCH ACROSS ALL CHUNKS")
    print("=" * 60)

    for keyword in keywords:

        print(f"\nSearching for: {keyword}")

        found = False

        for i, doc in enumerate(chunks, start=1):

            if keyword.lower() in doc.page_content.lower():

                page = doc.metadata.get("page", "unknown")

                if isinstance(page, int):
                    page += 1

                print(f"\nChunk: {i}")
                print(f"Page: {page}")
                print("-" * 40)

                print(doc.page_content)

                found = True

        if not found:
            print("No matching chunk found.")


# ============================================================
# EVALUATE BENCHMARK QUESTIONS
# ============================================================

def evaluate_questions(retriever, answer_chain):

    results = []

    total = len(EVALUATION_DATASET)

    for index, item in enumerate(EVALUATION_DATASET, start=1):

        question = item["question"]

        print(
            f"\n[{index}/{total}] "
            f"Evaluating Question {item['id']}"
        )

        print(f"Question: {question}")

        try:

            # Retrieve documents once
            docs = retriever.invoke(question)

            # Format context
            context = format_docs(docs)

            # Generate answer
            answer = answer_chain.invoke({
                "context": context,
                "question": question
            })

            retrieved_pages = get_retrieved_pages(docs)

            expected_pages = item.get(
                "expected_pages", []
            ) or []

            # Calculate expected-page coverage
            if expected_pages:

                matched_pages = set(expected_pages).intersection(
                    retrieved_pages
                )

                retrieval_hit = bool(matched_pages)

                page_coverage = (
                    len(matched_pages) /
                    len(set(expected_pages))
                )

            else:

                retrieval_hit = ""
                page_coverage = ""

            result = {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "reference_answer": item["reference_answer"],
                "generated_answer": answer,
                "expected_pages": ", ".join(
                    map(str, expected_pages)
                ),
                "retrieved_pages": ", ".join(
                    map(str, retrieved_pages)
                ),
                "retrieval_hit": retrieval_hit,
                "page_coverage": page_coverage,
                "answerable": item["answerable"],
                "answer_correct": "",
                "source_correct": ""
            }

            results.append(result)

            print(f"Retrieved pages: {retrieved_pages}")
            print(f"Answer: {answer[:300]}")

        except Exception as e:

            print(
                f"Error evaluating question {item['id']}: {e}"
            )

            results.append({
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "reference_answer": item["reference_answer"],
                "generated_answer": f"ERROR: {e}",
                "expected_pages": ", ".join(
                    map(
                        str,
                        item.get("expected_pages", []) or []
                    )
                ),
                "retrieved_pages": "",
                "retrieval_hit": "",
                "page_coverage": "",
                "answerable": item["answerable"],
                "answer_correct": "",
                "source_correct": ""
            })

    return results


# ============================================================
# RETRY QUESTIONS THAT FAILED DURING THE PREVIOUS EVALUATION
# ============================================================

def retry_failed_questions(retriever, answer_chain):

    """
    Read the existing evaluation CSV, retry rows whose generated_answer
    starts with ERROR:, and update only those rows.

    Existing manual labels such as answer_correct and source_correct
    are preserved.
    """

    if not os.path.exists(OUTPUT_FILE):
        raise FileNotFoundError(
            f"{OUTPUT_FILE} was not found. "
            "Run the full evaluation first."
        )

    df = pd.read_csv(OUTPUT_FILE)

    if "generated_answer" not in df.columns:
        raise ValueError(
            f"{OUTPUT_FILE} does not contain a generated_answer column."
        )

    failed_rows = df[
        df["generated_answer"]
        .fillna("")
        .astype(str)
        .str.startswith("ERROR:")
    ]

    if failed_rows.empty:
        print("\nNo failed questions found. Nothing to retry.")
        return

    print(
        f"\nFound {len(failed_rows)} failed question(s) "
        f"in {OUTPUT_FILE}."
    )

    for row_index in failed_rows.index:

        question_id = int(df.at[row_index, "id"])

        item = next(
            (
                question_item
                for question_item in EVALUATION_DATASET
                if int(question_item["id"]) == question_id
            ),
            None
        )

        if item is None:
            print(
                f"Question {question_id} is not present in "
                "EVALUATION_DATASET. Skipping."
            )
            continue

        question = item["question"]

        print("\n" + "=" * 60)
        print(f"Retrying Question {question_id}")
        print("=" * 60)
        print(f"Question: {question}")

        succeeded = False

        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):

            try:

                # Retrieve context again for this question
                docs = retriever.invoke(question)
                context = format_docs(docs)

                # Generate the answer
                answer = answer_chain.invoke({
                    "context": context,
                    "question": question
                })

                # Recalculate retrieval information
                retrieved_pages = get_retrieved_pages(docs)
                expected_pages = item.get("expected_pages", []) or []

                if expected_pages:

                    matched_pages = (
                        set(expected_pages).intersection(retrieved_pages)
                    )

                    retrieval_hit = bool(matched_pages)

                    page_coverage = (
                        len(matched_pages) / len(set(expected_pages))
                    )

                else:

                    retrieval_hit = ""
                    page_coverage = ""

                # Update only the failed row.
                # Existing manual evaluation labels remain unchanged.
                df.at[row_index, "generated_answer"] = answer

                df.at[row_index, "retrieved_pages"] = ", ".join(
                    map(str, retrieved_pages)
                )

                df.at[row_index, "retrieval_hit"] = retrieval_hit
                df.at[row_index, "page_coverage"] = page_coverage

                print(f"Question {question_id} succeeded.")
                print(f"Retrieved pages: {retrieved_pages}")
                print(f"Answer: {answer[:500]}")

                succeeded = True
                break

            except Exception as error:

                print(
                    f"Attempt {attempt}/{MAX_RETRY_ATTEMPTS} failed "
                    f"for Question {question_id}: {error}"
                )

                if attempt < MAX_RETRY_ATTEMPTS:

                    print(
                        f"Waiting {RETRY_WAIT_SECONDS} seconds "
                        "before retrying..."
                    )

                    time.sleep(RETRY_WAIT_SECONDS)

        if not succeeded:

            print(
                f"Question {question_id} could not be completed. "
                "The original error entry remains in the CSV."
            )

    # Save all rows, including existing manual labels
    df.to_csv(OUTPUT_FILE, index=False)

    remaining_failures = (
        df["generated_answer"]
        .fillna("")
        .astype(str)
        .str.startswith("ERROR:")
        .sum()
    )

    print("\nRetry process completed.")
    print(f"Updated results saved to: {OUTPUT_FILE}")
    print(f"Failed questions remaining: {remaining_failures}")


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

def save_results(results):

    if not results:
        print("No results to save.")
        return

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {OUTPUT_FILE}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    # Check API key
    if not os.getenv("GROQ_API_KEY"):

        raise ValueError(
            "GROQ_API_KEY not found. Check your .env file."
        )

    # Check PDF
    if not os.path.exists(PDF_PATH):

        raise FileNotFoundError(
            f"{PDF_PATH} not found. "
            "Place the PDF in the project folder."
        )

    print("Starting HYBRID RAG evaluation...")

    # Load and split the PDF
    chunks = load_and_split_pdf(PDF_PATH)

    # Create hybrid retrieval pipeline
    retriever, answer_chain = create_rag_pipeline(chunks)

    # Optional diagnostics. These do not call the LLM.
    if RUN_DEBUG_CHECKS:

        inspect_page_chunks(chunks, 5)

        search_chunks_by_keyword(
            chunks,
            [
                "nuScenes",
                "Lloc",
                "render",
                "Adam",
                "optimizer",
                "learning rate"
            ]
        )

        debug_retrieval(
            retriever,
            "Which dataset was used to evaluate DrivingForward?"
        )

        debug_retrieval(
            retriever,
            "What is the overall loss function of DrivingForward?"
        )

    # Current task: retry only failed rows in the existing CSV
    if RETRY_FAILED_ONLY:

        retry_failed_questions(retriever, answer_chain)

    # Run the full benchmark only when explicitly selected
    elif RUN_FULL_EVALUATION:

        results = evaluate_questions(retriever, answer_chain)

        save_results(results)

        print("\nHybrid evaluation completed.")
        print(f"Questions processed: {len(results)}")
        print(f"Results saved in: {OUTPUT_FILE}")

    else:

        print(
            "\nNo evaluation mode selected. "
            "Set RETRY_FAILED_ONLY or RUN_FULL_EVALUATION to True."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

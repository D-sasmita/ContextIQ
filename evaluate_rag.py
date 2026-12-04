
import os
import csv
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
OUTPUT_FILE = "evaluation_results_hybrid.csv"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

RETRIEVER_K = 5

# Reciprocal Rank Fusion parameter
RRF_K = 60

# Run complete evaluation
RUN_FULL_EVALUATION = True


# ============================================================
# RAG PROMPT
# ============================================================

PROMPT_TEXT = """
You are a helpful assistant that answers questions using only the
provided context, which may come from one or more PDF documents.

Instructions:
- Answer using only the information in the context below.
- Do not use outside knowledge or make up information.
- If context is drawn from multiple chunks, synthesize the
  information when relevant.
- Answer all parts of the question.
- Include important numerical values, equations, and technical details
  when they are available in the context.
- Preserve technical distinctions made in the paper.
- If the answer is not present in the context, clearly say:
  "The information was not found in the document(s)."

Context:
{context}

Question:
{question}

Answer:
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

    # Step 1: Load and split PDF
    chunks = load_and_split_pdf(PDF_PATH)

    # Step 2: Inspect page 5 extraction
    inspect_page_chunks(chunks, 5)

    # Step 3: Create hybrid pipeline
    retriever, answer_chain = create_rag_pipeline(chunks)

    # Step 4: Search original chunks using keywords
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

    # Step 5: Debug hybrid retrieval for Q2
    debug_retrieval(
        retriever,
        "Which dataset was used to evaluate DrivingForward?"
    )

    # Step 6: Debug hybrid retrieval for Q13
    debug_retrieval(
        retriever,
        "What is the overall loss function of DrivingForward?"
    )

    # Step 7: Run full benchmark
    if RUN_FULL_EVALUATION:

        results = evaluate_questions(
            retriever,
            answer_chain
        )

        # Step 8: Save results
        save_results(results)

        print("\nHybrid evaluation completed.")
        print(f"Questions processed: {len(results)}")
        print(f"Results saved in: {OUTPUT_FILE}")

    else:

        print("\nDebugging completed. Full evaluation skipped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

# ContextIQ | AI Research Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![BM25](https://img.shields.io/badge/BM25-Hybrid%20Retrieval-blueviolet)
![Groq](https://img.shields.io/badge/Groq-LLM%20Inference-black)
![License](https://img.shields.io/badge/License-MIT-green)

**ContextIQ** is an AI-powered research assistant that allows users to upload research papers and ask questions about their content. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant document passages and generate answers grounded in the uploaded PDFs.

The project explores retrieval quality, prompt design, and answer accuracy through a structured evaluation benchmark.

**Live Demo:** https://pdf-app-langchain-ixvw2omx7spihzzmqtpp9q.streamlit.app/

---

## Features

- **Multi-PDF Upload:** Upload multiple research papers and query their content.
- **Document-Grounded Answers:** Generate responses using retrieved document content.
- **Source Attribution:** Display source filenames and page numbers for retrieved information.
- **Session-Based Chat History:** Display previous questions and answers within the current application session.
- **Broad Query Handling:** Handle summary and overview questions by collecting representative content from uploaded documents.
- **Adaptive Retrieval:** Adjust retrieval breadth based on the number of uploaded documents.
- **Context-Aware Prompting:** Apply grounding, completeness, and technical accuracy instructions to generated answers.
- **Unanswerable Question Handling:** Indicate when the requested information cannot be found in the available document context.

## Architecture

### Application RAG Pipeline

```text
             PDF Documents
                   |
                   v
             PDF Extraction
                   |
                   v
             Text Chunking
                   |
                   v
             Text Embeddings
                   |
                   v
              FAISS Index
                   |
                   v
             User Question
                   |
                   v
          Similarity Retrieval
                   |
                   v
          Retrieved Documents
                   |
                   v
          Prompt Construction
                   |
                   v
             Groq LLM
                   |
                   v
          Grounded Answer
                   |
                   v
        Answer + Source References
```

### Hybrid Retrieval Evaluation Pipeline

A separate evaluation pipeline combines semantic and keyword-based retrieval.

```text
                 User Question
                       |
             +---------+---------+
             |                   |
             v                   v
       FAISS Retrieval       BM25 Retrieval
       (Semantic Search)     (Keyword Search)
             |                   |
             +---------+---------+
                       |
                       v
           Reciprocal Rank Fusion
                       |
                       v
              Top-K Documents
                       |
                       v
              Prompt Construction
                       |
                       v
                  Groq LLM
                       |
                       v
              Generated Answer
                       |
                       v
             Evaluation Results
```

The hybrid retriever uses Reciprocal Rank Fusion (RRF) to combine the rankings produced by FAISS and BM25.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG pipeline orchestration |
| PyPDF | PDF text extraction |
| RecursiveCharacterTextSplitter | Document chunking |
| Hugging Face Embeddings | Text embedding generation |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid ranking |
| Groq | LLM inference |
| Pandas | Evaluation data processing |
| Scikit-learn / Python metrics | Evaluation support |

**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`

**LLM:** `openai/gpt-oss-20b`

## How RAG Works

1. PDF documents are loaded and their text is extracted.
2. Extracted text is divided into chunks of approximately 1,000 characters with 150-character overlap.
3. Hugging Face generates embeddings for each chunk.
4. FAISS stores the embeddings in a vector index.
5. The user's question is used to retrieve relevant document chunks.
6. Retrieved chunks and the question are inserted into a structured prompt.
7. Groq generates an answer using the retrieved context.
8. Source filenames and page numbers are displayed alongside the answer.

For broad questions such as summaries and overviews, the application collects representative chunks from each uploaded document rather than relying exclusively on similarity search.

## Retrieval Improvements

The project includes a hybrid retrieval experiment to evaluate the combination of semantic and keyword-based search.

### Retrieval Methods

**1. FAISS Semantic Retrieval**

Uses vector embeddings to identify passages that are semantically similar to the user's question.

**2. BM25 Keyword Retrieval**

Uses keyword matching and term relevance to retrieve passages containing important query terms.

**3. Reciprocal Rank Fusion (RRF)**

Combines the ranked results from both retrieval methods.

The current evaluation configuration uses:

| Parameter | Value |
|---|---:|
| FAISS Top-K | 5 |
| BM25 Top-K | 5 |
| RRF Constant | 60 |
| FAISS Weight | 0.5 |
| BM25 Weight | 0.5 |
| Final Retrieved Chunks | 5 |

## RAG Evaluation

A structured evaluation benchmark was created using the research paper:

**DrivingForward: Feed-forward 3D Gaussian Splatting for Driving Scene Reconstruction from Flexible Surround-view Input**

The benchmark contains 20 questions covering:

- Research objectives and datasets
- Model architecture and network components
- Training and inference procedures
- Loss functions and optimization
- Experimental settings
- Evaluation metrics and numerical results
- Ablation studies
- Unanswerable questions

Of the 20 questions, 19 are answerable from the paper and one is intentionally unanswerable.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Answer Accuracy | Percentage of answerable questions receiving correct answers |
| Source Accuracy | Percentage of answerable questions with correctly identified supporting sources |
| Retrieval Hit Rate | Percentage of answerable questions retrieving at least one expected page |
| Page Coverage | Average proportion of expected pages retrieved |

### Prompt Experiment Results

Three configurations were evaluated:

1. **Hybrid Baseline:** Initial hybrid retrieval configuration.
2. **Prompt v1:** Improved instructions for grounding, completeness, and technical accuracy.
3. **Prompt v2:** More detailed instructions emphasizing technical terminology, training versus inference distinctions, numerical completeness, and answer quality.

#### Results

| Evaluation Metric | Hybrid Baseline | Prompt v1 | Prompt v2 |
|---|---:|---:|---:|
| Answer Accuracy | 68.42% | 73.68% | 73.68% |
| Source Accuracy | 89.47% | 94.74% | 94.74% |
| Retrieval Hit Rate | 100.00% | 100.00% | 100.00% |
| Page Coverage | 92.11% | 92.11% | 92.11% |

<sub>Evaluation based on 19 answerable questions. Accuracy and source labels were manually assigned. Retrieval hit rate and page coverage were calculated using expected page references.</sub>

### Evaluation Findings

- Prompt v1 improved answer accuracy by 5.26 percentage points compared with the hybrid baseline.
- Source accuracy improved by 5.27 percentage points.
- Prompt v2 maintained the same measured accuracy as Prompt v1.
- Retrieval hit rate remained at 100% across all three experiments.
- Some generated answers omitted technical details and numerical results even when relevant information was retrieved.

These results indicate that answer generation and context utilization remain areas for improvement.

## Project Structure

```text
ContextIQ/
│
├── app.py
├── evaluate_rag.py
├── evaluation_dataset.py
├── evaluation_metrics.py
├── update_evaluation.py
│
├── DrivingForward.pdf
│
├── evaluation_results_hybrid.csv
├── evaluation_results_k3.csv
├── evaluation_results_prompt_v1.csv
├── evaluation_results_prompt_v2.csv
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/D-sasmita/ContextIQ.git

cd ContextIQ
```

Create and activate a virtual environment:

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from [Groq Console](https://console.groq.com/keys).

## Run the Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

Upload one or more PDFs and start asking questions.

## Run the Evaluation

Run the hybrid retrieval evaluation:

```bash
python evaluate_rag.py
```

Update the manual evaluation labels:

```bash
python update_evaluation.py
```

Calculate evaluation metrics:

```bash
python evaluation_metrics.py
```

The evaluation scripts generate and analyze CSV results for comparing retrieval and prompt configurations.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
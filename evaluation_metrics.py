
import pandas as pd

# Load Prompt v2 evaluation results
df = pd.read_csv("evaluation_results_prompt_v2.csv")

# Exclude unanswerable questions
answerable_df = df[df["answerable"] == True].copy()

total = len(answerable_df)

if total == 0:
    raise ValueError("No answerable questions found.")

# Calculate metrics
answer_accuracy = (
    answerable_df["answer_correct"].sum() / total
) * 100

source_accuracy = (
    answerable_df["source_correct"].sum() / total
) * 100

retrieval_hit_rate = (
    answerable_df["retrieval_hit"].sum() / total
) * 100

page_coverage = (
    answerable_df["page_coverage"].mean()
) * 100

# Display results
print("\n--- Prompt v2 Hybrid RAG Evaluation ---")
print(f"Answer Accuracy:     {answer_accuracy:.2f}%")
print(f"Source Accuracy:     {source_accuracy:.2f}%")
print(f"Retrieval Hit Rate:  {retrieval_hit_rate:.2f}%")
print(f"Page Coverage:       {page_coverage:.2f}%")

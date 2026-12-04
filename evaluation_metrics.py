import pandas as pd

df = pd.read_csv("evaluation_results_hybrid.csv")

# Exclude the unanswerable question (ID 20)
answerable_df = df[df["answerable"] == True]

total = len(answerable_df)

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
    answerable_df["page_coverage"].sum() / total
) * 100

print("\n--- Hybrid RAG Evaluation ---")
print(f"Answer Accuracy:     {answer_accuracy:.2f}%")
print(f"Source Accuracy:     {source_accuracy:.2f}%")
print(f"Retrieval Hit Rate:  {retrieval_hit_rate:.2f}%")
print(f"Page Coverage:       {page_coverage:.2f}%")
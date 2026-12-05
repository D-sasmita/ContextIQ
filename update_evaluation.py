import pandas as pd

# Load revised prompt evaluation results
#df = pd.read_csv("evaluation_results_prompt_v1.csv")
df = pd.read_csv("evaluation_results_prompt_v2.csv")

# Manual evaluation labels
# Format: question_id: (answer_correct, source_correct)
labels = {
    1: (True, True),
    2: (True, True),
    3: (True, True),
    4: (True, True),
    5: (False, True),
    6: (True, True),
    7: (True, True),
    8: (False, False),
    9: (True, True),
    10: (True, True),
    11: (False, True),
    12: (True, True),
    13: (True, True),
    14: (True, True),
    15: (True, True),
    16: (True, True),
    17: (False, True),
    18: (True, True),
    19: (False, True),
    20: (True, True)
}

# Check that every question has an evaluation label
missing_ids = set(df["id"].astype(int)) - set(labels.keys())

if missing_ids:
    raise ValueError(f"Missing evaluation labels for questions: {missing_ids}")

# Update evaluation columns
df["answer_correct"] = df["id"].astype(int).map(
    lambda x: labels[x][0]
)

df["source_correct"] = df["id"].astype(int).map(
    lambda x: labels[x][1]
)

# Save separately to preserve the original baseline
df.to_csv("evaluation_results_prompt_v1.csv", index=False)

print("Prompt v1 evaluation labels updated successfully!")
print(df[["id", "answer_correct", "source_correct"]])
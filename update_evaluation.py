import pandas as pd

# Load your existing evaluation results
df = pd.read_csv("evaluation_results_hybrid.csv")

# Manual evaluation labels
labels = {
    1: (False, True),
    2: (True, True),
    3: (True, True),
    4: (True, True),
    5: (False, False),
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

# Update the two columns using question IDs
df["answer_correct"] = df["id"].map(
    lambda x: labels[int(x)][0]
)

df["source_correct"] = df["id"].map(
    lambda x: labels[int(x)][1]
)

# Save the updated CSV
df.to_csv("evaluation_results_hybrid.csv", index=False)

print("Evaluation labels updated successfully!")
print(df[["id", "answer_correct", "source_correct"]])
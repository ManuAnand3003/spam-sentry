import pandas as pd

# Input and output paths
input_file = "load_data.txt"
output_file = "spam_data.csv"

# Read the tab-separated file
df = pd.read_csv(input_file, sep="\t", header=None, names=["label", "message"])

# Save to CSV
df.to_csv(output_file, index=False)

print(f"✅ Converted and saved as {output_file}")

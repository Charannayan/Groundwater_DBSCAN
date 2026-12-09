
import pandas as pd

input_file = "groundwater.csv"
output_file = "groundwater_sample.csv"

chunks = []

for chunk in pd.read_csv(input_file, chunksize=100000):
    chunks.append(chunk)
    if sum(len(x) for x in chunks) >= 500000:
        break

sample = pd.concat(chunks, ignore_index=True)
sample.to_csv(output_file, index=False)

print("Sample created:", len(sample), "rows")

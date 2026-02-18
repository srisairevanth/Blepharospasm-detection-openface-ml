import os
import pandas as pd

folder_path = "C:\\Users\\sai\\OneDrive\\Desktop\\Normal"

files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]

print("Testing file:", files[0])

test_file = os.path.join(folder_path, files[0])

df = pd.read_csv(test_file)

print("Number of columns detected:", len(df.columns))
print(df.columns.tolist())

import os
import pandas as pd

folder_path = "C:\\Users\\sai\\OneDrive\\Desktop\\Normal"

target_columns = [
    "frame", "timestamp", "confidence",
]

target_columns += [f"x_{i}" for i in range(36, 48)]
target_columns += [f"y_{i}" for i in range(36, 48)]

target_columns += [
    "AU45_r", "AU45_c",
    "AU06_r", "AU06_c",
    "AU07_r", "AU07_c"
]

all_data = []

for file in os.listdir(folder_path):
    
    # 🔥 CRITICAL FIX — skip merged file & python files
    if not file.endswith(".csv"):
        continue
    if file == "final_merged_dataset.csv":
        continue
    
    file_path = os.path.join(folder_path, file)
    print(f"Processing: {file}")
    
    df = pd.read_csv(file_path)
    
    # remove leading spaces
    df.columns = df.columns.str.strip()
    
    df = df[target_columns]
    
    video_id = os.path.splitext(file)[0]
    df["video_id"] = video_id
    
    all_data.append(df)

# Merge
final_dataset = pd.concat(all_data, ignore_index=True)

# Save OUTSIDE the folder (recommended)
output_path = "C:\\Users\\sai\\OneDrive\\Desktop\\Normal\\final_merged_dataset.csv"
final_dataset.to_csv(output_path, index=False)

print("\nDataset successfully created")
print("Total rows:", len(final_dataset))
print("Total columns:", len(final_dataset.columns))

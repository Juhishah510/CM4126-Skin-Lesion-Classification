import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# Ensure processed directories exist
os.makedirs(os.path.join(PROCESSED_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(PROCESSED_DIR, "val"), exist_ok=True)
os.makedirs(os.path.join(PROCESSED_DIR, "test"), exist_ok=True)

METADATA_CSV = os.path.join(RAW_DIR, "metadata.csv")

if not os.path.isfile(METADATA_CSV):
    raise FileNotFoundError(f"Metadata file not found at {METADATA_CSV}. Run download_ham10000.ps1 first.")

# Load metadata
meta = pd.read_csv(METADATA_CSV)

# The HAM10000 CSV has a column "dx" for diagnosis (class label) and "image_id" for filename (without extension)
meta["label"] = meta["dx"]
meta["filename"] = meta["image_id"].apply(lambda x: f"{x}.jpg")

# Stratified split
train_val, test = train_test_split(meta, test_size=0.15, stratify=meta["label"], random_state=42)
train, val = train_test_split(train_val, test_size=0.1765, stratify=train_val["label"], random_state=42)  # 0.1765 ≈ 15/85 to get overall 70/15/15

# Helper to copy files into split folders
def copy_split(df, split_name):
    dest_dir = os.path.join(PROCESSED_DIR, split_name)
    os.makedirs(dest_dir, exist_ok=True)
    for _, row in df.iterrows():
        src = os.path.join(RAW_DIR, "images", row["filename"])
        dst = os.path.join(dest_dir, row["filename"])
        if os.path.isfile(src):
            # Use copy2 to preserve metadata
            import shutil
            shutil.copy2(src, dst)
        else:
            print(f"Warning: image file not found {src}")

copy_split(train, "train")
copy_split(val, "val")
copy_split(test, "test")

print("Dataset split completed. Files copied to processed/ folder.")


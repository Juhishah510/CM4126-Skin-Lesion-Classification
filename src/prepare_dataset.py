import os
import shutil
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

# Split by lesion_id so that images from the same lesion cannot appear in
# more than one partition. A lesion-level table retains one record per lesion
# and uses its dominant diagnosis for stratification.
lesion_table = (
    meta.groupby("lesion_id", as_index=False)
    .agg(dominant_label=("label", lambda values: values.mode().iloc[0]))
)

train_val_lesions, test_lesions = train_test_split(
    lesion_table,
    test_size=0.15,
    stratify=lesion_table["dominant_label"],
    random_state=42,
)
train_lesions, val_lesions = train_test_split(
    train_val_lesions,
    test_size=0.1764705882,
    stratify=train_val_lesions["dominant_label"],
    random_state=42,
)

train_ids = set(train_lesions["lesion_id"])
val_ids = set(val_lesions["lesion_id"])
test_ids = set(test_lesions["lesion_id"])
train = meta[meta["lesion_id"].isin(train_ids)].copy()
val = meta[meta["lesion_id"].isin(val_ids)].copy()
test = meta[meta["lesion_id"].isin(test_ids)].copy()

# Save CSV partitions for direct notebook and script loading.
for split_name, split_df in (("train", train), ("val", val), ("test", test)):
    split_df.to_csv(os.path.join(PROCESSED_DIR, f"{split_name}.csv"), index=False)

# Helper to copy files into split folders
def copy_split(df, split_name):
    dest_dir = os.path.join(PROCESSED_DIR, split_name)
    os.makedirs(dest_dir, exist_ok=True)
    for _, row in df.iterrows():
        src = os.path.join(RAW_DIR, "images", row["filename"])
        dst = os.path.join(dest_dir, row["filename"])
        if os.path.isfile(src):
            shutil.copy2(src, dst)
        else:
            print(f"Warning: image file not found {src}")

copy_split(train, "train")
copy_split(val, "val")
copy_split(test, "test")

print(
    f"Dataset split completed: {len(train)} train, {len(val)} validation, "
    f"{len(test)} test; lesion IDs are kept within a single partition."
)


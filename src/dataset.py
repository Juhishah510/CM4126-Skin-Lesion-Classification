import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pandas as pd

class HAM10000Dataset(Dataset):
    """PyTorch Dataset for HAM10000 skin lesion classification.
    Reads split CSVs (train.csv, val.csv, test.csv) from data/processed
    and references original images directly in data/raw/images/.
    """
    def __init__(self, root_dir, split="train", transform=None):
        project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.images_dir = os.path.join(project_dir, "data", "raw", "images")
        self.transform = transform
        
        split_csv = os.path.join(project_dir, "data", "processed", f"{split}.csv")
        if not os.path.isfile(split_csv):
            raise FileNotFoundError(f"Split CSV not found: {split_csv}")
            
        self.df = pd.read_csv(split_csv)
        self.classes = sorted(['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # Verify valid files
        self.samples = []
        for _, row in self.df.iterrows():
            img_path = os.path.join(self.images_dir, f"{row['image_id']}.jpg")
            if os.path.isfile(img_path):
                self.samples.append((img_path, row['dx']))
                
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_str = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image_np = np.array(image)
        
        if self.transform:
            augmented = self.transform(image=image_np)
            image = augmented["image"]
        else:
            image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
            
        label = self.class_to_idx[label_str]
        return image, label

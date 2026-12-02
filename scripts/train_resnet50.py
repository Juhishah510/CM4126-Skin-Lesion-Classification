import os
import sys
import pathlib
import random
import time

project_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.dataset import HAM10000Dataset
from src.transforms import get_train_transforms, get_val_transforms


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)
    data_dir = project_root / "data" / "processed"
    raw_dir = project_root / "data" / "raw"
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(raw_dir / "metadata.csv")
    classes = sorted(meta["dx"].unique())
    num_classes = len(classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Classes ({num_classes}): {classes}", flush=True)

    # Load pretrained ResNet-50 (IMAGENET1K_V1 cached locally)
    full_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    for p in full_model.parameters():
        p.requires_grad = False
    full_model.fc = nn.Linear(in_features=2048, out_features=num_classes)

    backbone = nn.Sequential(*list(full_model.children())[:-1]).to(device).eval()

    train_dataset = HAM10000Dataset(root_dir=str(data_dir), split="train", transform=get_train_transforms())
    val_dataset = HAM10000Dataset(root_dir=str(data_dir), split="val", transform=get_val_transforms())
    test_dataset = HAM10000Dataset(root_dir=str(data_dir), split="test", transform=get_val_transforms())

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    def extract_features(loader, name):
        print(f"Extracting ResNet-50 features for {name} ({len(loader.dataset)} samples)...", flush=True)
        feats_list, labels_list = [], []
        t0 = time.time()
        with torch.no_grad():
            for idx, (imgs, labels) in enumerate(loader, 1):
                feats = backbone(imgs.to(device)).flatten(1)
                feats_list.append(feats.cpu())
                labels_list.append(labels)
                if idx % 20 == 0 or idx == len(loader):
                    print(f"  [{name}] {idx}/{len(loader)} batches ({time.time()-t0:.1f}s)", flush=True)
        return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)

    train_x, train_y = extract_features(train_loader, "Train")
    val_x, val_y = extract_features(val_loader, "Val")
    test_x, test_y = extract_features(test_loader, "Test")

    # Inverse class-frequency weighted Cross-Entropy loss (matching ResNet-18 protocol)
    class_counts = np.bincount(train_y.numpy(), minlength=num_classes)
    class_weights = len(train_y) / (num_classes * class_counts.astype(np.float32))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    classifier_head = nn.Linear(2048, num_classes).to(device)
    optimizer = torch.optim.Adam(classifier_head.parameters(), lr=1e-3, weight_decay=1e-4)
    feat_train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=64, shuffle=True)

    best_val_f1 = -1.0
    best_head_state = None
    for epoch in range(1, 16):
        classifier_head.train()
        total_loss = 0.0
        for bx, by in feat_train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = classifier_head(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)

        classifier_head.eval()
        with torch.no_grad():
            v_preds = classifier_head(val_x.to(device)).argmax(dim=1).cpu().numpy()
        val_acc = accuracy_score(val_y.numpy(), v_preds)
        _, _, val_f1, _ = precision_recall_fscore_support(val_y.numpy(), v_preds, average="weighted", zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_head_state = {k: v.cpu().clone() for k, v in classifier_head.state_dict().items()}
        print(f"Epoch [{epoch:02d}/15] Loss: {total_loss/len(train_x):.4f} | Val Acc: {val_acc:.4f} | Val Weighted F1: {val_f1:.4f}", flush=True)

    classifier_head.load_state_dict(best_head_state)
    classifier_head.eval()
    with torch.no_grad():
        test_preds = classifier_head(test_x.to(device)).argmax(dim=1).cpu().numpy()
    test_acc = accuracy_score(test_y.numpy(), test_preds)
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(test_y.numpy(), test_preds, average="weighted", zero_division=0)
    print(f"\nResNet-50 Test Acc: {test_acc*100:.2f}% | Prec: {test_prec:.4f} | Rec: {test_rec:.4f} | Weighted F1: {test_f1:.4f}")

    full_model.fc.load_state_dict(best_head_state)
    ckpt_path = checkpoint_dir / "best_resnet50.pth"
    torch.save({
        "model_state_dict": full_model.state_dict(),
        "test_acc": test_acc,
        "test_prec": test_prec,
        "test_f1": test_f1,
        "classes": classes,
    }, ckpt_path)
    print(f"Saved ResNet-50 checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()

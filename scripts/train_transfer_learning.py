import os
import sys
import pathlib

# Ensure project root is in sys.path
project_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from src.dataset import HAM10000Dataset
from src.transforms import get_train_transforms, get_val_transforms
from src.models import get_resnet18

def main():
    project_root = pathlib.Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "processed"
    raw_dir = project_root / "data" / "raw"
    checkpoint_dir = project_root / "checkpoints"
    results_dir = project_root / "results"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    meta_path = raw_dir / "metadata.csv"
    meta = pd.read_csv(meta_path)
    classes = sorted(meta["dx"].unique())
    num_classes = len(classes)

    print(f"Classes ({num_classes}): {classes}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Pretrained ResNet18 Backbone
    print("Loading Pretrained ResNet18...")
    full_model = get_resnet18(num_classes=num_classes, pretrained=True, freeze=True)
    
    # Feature extractor is everything before the final fc
    backbone = nn.Sequential(*list(full_model.children())[:-1])
    backbone = backbone.to(device)
    backbone.eval()

    # 2. Datasets
    train_dataset = HAM10000Dataset(root_dir=str(data_dir), split="train", transform=get_train_transforms())
    val_dataset   = HAM10000Dataset(root_dir=str(data_dir), split="val",   transform=get_val_transforms())
    test_dataset  = HAM10000Dataset(root_dir=str(data_dir), split="test",  transform=get_val_transforms())

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=64, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False, num_workers=0)

    # 3. Fast Feature Extraction
    def extract_features(loader, name):
        print(f"Extracting features for {name} ({len(loader.dataset)} samples)...", flush=True)
        features_list = []
        labels_list = []
        t0 = time.time()
        with torch.no_grad():
            for idx, (imgs, labels) in enumerate(loader):
                imgs = imgs.to(device)
                feats = backbone(imgs) # Shape: (batch, 512, 1, 1)
                feats = feats.squeeze(-1).squeeze(-1) # (batch, 512)
                features_list.append(feats.cpu())
                labels_list.append(labels)
                if (idx + 1) % 25 == 0 or (idx + 1) == len(loader):
                    print(f"  [{idx+1}/{len(loader)}] extracted in {time.time()-t0:.1f}s", flush=True)
        all_feats = torch.cat(features_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        return all_feats, all_labels

    train_x, train_y = extract_features(train_loader, "Train")
    val_x, val_y     = extract_features(val_loader, "Val")
    test_x, test_y   = extract_features(test_loader, "Test")

    print(f"Features ready! Train: {train_x.shape}, Val: {val_x.shape}, Test: {test_x.shape}")

    # 4. Train Classification Head on Pre-extracted Features
    feat_train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=64, shuffle=True)
    classifier_head = nn.Linear(512, num_classes).to(device)

    # Compute class weights for loss function to combat the 66.9% Nevi imbalance
    class_counts = np.bincount(train_y.numpy(), minlength=num_classes)
    total_samples = len(train_y)
    class_weights = total_samples / (num_classes * class_counts.astype(np.float32))
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Inverse class weights: {class_weights}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.Adam(classifier_head.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_acc = 0.0
    best_head_state = None

    print("\n--- Training Transfer Learning Head (15 Epochs) ---")
    for epoch in range(1, 16):
        classifier_head.train()
        total_loss = 0.0
        preds_all, labels_all = [], []
        for bx, by in feat_train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = classifier_head(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
            preds_all.extend(out.argmax(dim=1).cpu().numpy())
            labels_all.extend(by.cpu().numpy())
        
        train_acc = accuracy_score(labels_all, preds_all)
        
        # Validation
        classifier_head.eval()
        with torch.no_grad():
            v_out = classifier_head(val_x.to(device))
            v_preds = v_out.argmax(dim=1).cpu().numpy()
            val_acc = accuracy_score(val_y.numpy(), v_preds)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_head_state = classifier_head.state_dict().copy()
        
        print(f"Epoch [{epoch}/15] Loss: {total_loss/len(train_x):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")
    classifier_head.load_state_dict(best_head_state)

    # 5. Evaluate on Held-Out Test Set (1,503 Samples)
    print("\n--- Evaluating Transfer Learning ResNet18 on Held-Out Test Set ---")
    classifier_head.eval()
    with torch.no_grad():
        test_out = classifier_head(test_x.to(device))
        test_preds = test_out.argmax(dim=1).cpu().numpy()
        test_true = test_y.numpy()

    test_acc = accuracy_score(test_true, test_preds)
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(test_true, test_preds, average="weighted")
    cm = confusion_matrix(test_true, test_preds)

    print(f"ResNet18 Test Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"ResNet18 Weighted F1   : {test_f1:.4f}")
    print(f"ResNet18 Precision     : {test_prec:.4f}")
    print(f"ResNet18 Recall        : {test_rec:.4f}")

    # 6. Save Model Checkpoint
    full_model.fc.load_state_dict(best_head_state)
    ckpt_path = checkpoint_dir / "best_resnet18.pth"
    torch.save({
        "model_state_dict": full_model.state_dict(),
        "test_acc": test_acc,
        "test_f1": test_f1,
        "classes": classes
    }, ckpt_path)
    print(f"Saved full ResNet18 checkpoint to: {ckpt_path}")

    # 7. Plot and Save Confusion Matrix
    cm_path = results_dir / "confusion_resnet18.png"
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes, yticklabels=classes)
    plt.title("ResNet18 Transfer Learning — Confusion Matrix (Held-Out Test Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Clinical Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to: {cm_path}")

    # 8. Save comparison metrics summary
    metrics_summary = {
        "model": ["Baseline CNN", "Transfer Learning (ResNet18)"],
        "accuracy": [0.6760, test_acc],
        "weighted_f1": [0.6195, test_f1],
        "precision": [0.5927, test_prec],
        "recall": [0.6760, test_rec]
    }
    pd.DataFrame(metrics_summary).to_csv(results_dir / "comparison_metrics.csv", index=False)
    print("Comparison metrics saved to results/comparison_metrics.csv")

if __name__ == "__main__":
    main()

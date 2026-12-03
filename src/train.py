import argparse
import os
import sys
import pathlib

# Add the project root before importing project modules.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src.dataset import HAM10000Dataset
from src.transforms import get_train_transforms, get_val_transforms
from src.models import BaselineCNN, get_vgg16, get_resnet50, get_resnet18

def get_model(name, num_classes, freeze=True):
    if name == "baseline":
        return BaselineCNN(num_classes)
    elif name == "resnet18":
        return get_resnet18(num_classes, pretrained=True, freeze=freeze)
    elif name == "vgg16":
        return get_vgg16(num_classes, pretrained=True, freeze=freeze)
    elif name == "resnet50":
        return get_resnet50(num_classes, pretrained=True, freeze=freeze)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose baseline, resnet18, vgg16, or resnet50.")

def main():
    parser = argparse.ArgumentParser(description="Train skin lesion classification models")
    parser.add_argument("--model", choices=["baseline", "resnet18", "vgg16", "resnet50"], default="baseline", help="Model architecture")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--freeze", action="store_true", help="Freeze pretrained backbone (only for vgg/resnet)")
    parser.add_argument("--device", default=None, help="Device to use (e.g., cuda:0). If omitted, auto-detect.")
    args = parser.parse_args()

    # Project root (assumes this file lives in src/)
    project_root = pathlib.Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "processed"
    raw_dir = project_root / "data" / "raw"

    # Load metadata to get class list
    meta_path = raw_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata not found at {meta_path}. Run download_ham10000.ps1 first.")
    import pandas as pd
    meta = pd.read_csv(meta_path)
    classes = sorted(meta["dx"].unique())
    num_classes = len(classes)

    # Datasets & loaders
    train_dataset = HAM10000Dataset(root_dir=str(data_dir), split="train", transform=get_train_transforms())
    val_dataset   = HAM10000Dataset(root_dir=str(data_dir), split="val",   transform=get_val_transforms())
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model, num_classes, freeze=args.freeze)
    model = model.to(device)

    # If multiple GPUs are available, wrap with DataParallel
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_val_acc = 0.0
    checkpoint_dir = project_root / "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        for step, (imgs, labels) in enumerate(train_loader, start=1):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            if step % 25 == 0 or step == len(train_loader):
                print(f"  Step [{step}/{len(train_loader)}] Loss: {loss.item():.4f}", flush=True)
        epoch_loss = running_loss / len(train_dataset)
        train_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch [{epoch}/{args.epochs}] Train loss: {epoch_loss:.4f} Acc: {train_acc:.4f}")

        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"Validation Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = checkpoint_dir / f"best_{args.model}.pth"
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "classes": classes,
            }, ckpt_path)
            print(f"Saved new best checkpoint to {ckpt_path}")

if __name__ == "__main__":
    main()


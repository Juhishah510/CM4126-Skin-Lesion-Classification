import os
import pathlib
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset import HAM10000Dataset
from src.transforms import get_val_transforms


def load_checkpoint(ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    return checkpoint


def evaluate(model, loader, device, classes):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    return acc, precision, recall, f1, cm


def plot_confusion_matrix(cm, class_names, out_path):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained skin lesion model')
    parser.add_argument('--model', choices=['baseline', 'resnet18', 'vgg16', 'resnet50'], required=True)
    parser.add_argument('--checkpoint', required=True, help='Path to checkpoint file')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parents[1]
    raw_dir = project_root / 'data' / 'raw'
    processed_dir = project_root / 'data' / 'processed'

    meta_path = raw_dir / 'metadata.csv'
    meta = pd.read_csv(meta_path)
    classes = sorted(meta['dx'].unique())
    num_classes = len(classes)

    test_dataset = HAM10000Dataset(root_dir=str(processed_dir), split='test', transform=get_val_transforms())
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model architecture
    from src.models import BaselineCNN, get_vgg16, get_resnet50, get_resnet18
    if args.model == 'baseline':
        model = BaselineCNN(num_classes)
    elif args.model == 'resnet18':
        model = get_resnet18(num_classes, pretrained=False, freeze=False)
    elif args.model == 'vgg16':
        model = get_vgg16(num_classes, pretrained=False, freeze=False)
    else:
        model = get_resnet50(num_classes, pretrained=False, freeze=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)['model_state_dict'])
    model.to(device)

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    acc, precision, recall, f1, cm = evaluate(model, test_loader, device, classes)
    print(f'Test Accuracy: {acc:.4f}')
    print(f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')

    out_dir = project_root / 'results'
    os.makedirs(out_dir, exist_ok=True)
    plot_confusion_matrix(cm, classes, out_dir / f'confusion_{args.model}.png')
    print(f'Confusion matrix saved to {out_dir}')

if __name__ == '__main__':
    main()


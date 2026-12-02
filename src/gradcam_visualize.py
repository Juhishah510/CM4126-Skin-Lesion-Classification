"""Grad-CAM visualization for Skin Lesion Classification.
Generates overlay heatmaps on test images to explain model predictions.
"""
import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models import BaselineCNN, get_vgg16, get_resnet50
from src.transforms import get_val_transforms

def main():
    parser = argparse.ArgumentParser(description="Run Grad-CAM on trained model")
    parser.add_argument("--model", choices=["baseline", "vgg16", "resnet50"], default="baseline")
    parser.add_argument("--checkpoint", default="checkpoints/best_baseline.pth")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--output", default="results/gradcam_baseline.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Classes
    classes = sorted(['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'])
    num_classes = len(classes)

    # Initialize model architecture
    if args.model == "baseline":
        model = BaselineCNN(num_classes)
        # Target layer: last conv layer in features
        target_layers = [model.features[8]]
    elif args.model == "vgg16":
        model = get_vgg16(num_classes, pretrained=False, freeze=False)
        target_layers = [model.features[-1]]
    else:
        model = get_resnet50(num_classes, pretrained=False, freeze=False)
        target_layers = [model.layer4[-1]]

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Load test split
    test_csv = os.path.join("data", "processed", "test.csv")
    df_test = pd.read_csv(test_csv)
    
    # Pick distinct classes for visual inspection
    selected_rows = []
    for c in classes:
        matches = df_test[df_test["dx"] == c]
        if not matches.empty:
            selected_rows.append(matches.iloc[0])
        if len(selected_rows) >= args.num_samples:
            break

    transform = get_val_transforms()
    cam = GradCAM(model=model, target_layers=target_layers)

    fig, axes = plt.subplots(len(selected_rows), 3, figsize=(10, 3 * len(selected_rows)))
    if len(selected_rows) == 1:
        axes = np.expand_dims(axes, 0)

    for i, row in enumerate(selected_rows):
        img_id = row["image_id"]
        true_label = row["dx"]
        img_path = os.path.join("data", "raw", "images", f"{img_id}.jpg")
        
        orig_img = Image.open(img_path).convert("RGB")
        orig_img_resized = orig_img.resize((224, 224))
        rgb_norm = np.float32(orig_img_resized) / 255.0

        # Transform for model
        augmented = transform(image=np.array(orig_img_resized))
        input_tensor = augmented["image"].unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            pred_idx = output.argmax(dim=1).item()
            pred_label = classes[pred_idx]

        # Grad-CAM heatmap
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]
        cam_image = show_cam_on_image(rgb_norm, grayscale_cam, use_rgb=True)

        # Plot
        axes[i, 0].imshow(orig_img_resized)
        axes[i, 0].set_title(f"True: {true_label}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(grayscale_cam, cmap="jet")
        axes[i, 1].set_title("Grad-CAM Activation")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(cam_image)
        axes[i, 2].set_title(f"Overlay (Pred: {pred_label})")
        axes[i, 2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM visualization saved to {args.output}")

if __name__ == "__main__":
    main()

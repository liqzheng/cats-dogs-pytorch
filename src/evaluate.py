# src/evaluate.py
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    precision_recall_curve, roc_curve, roc_auc_score
)

# ---------------------------------------------------------
# 1. Make sure we can import model.py from the same folder
# ---------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from model import CatDogCNN, get_resnet18_binary  # import both models


def evaluate(
    model,
    data_loader,
    device: str = "cpu",
    save_dir: str = None
):
    """
    Evaluate the model and generate:
      - Accuracy, Precision, Recall, F1-score
      - Confusion matrix (print + heatmap)
      - Precision–Recall curve
      - ROC curve + AUC
      - Accuracy & F1 vs threshold curve
    """
    # Default save directory: <project_root>/runs_cats_dogs
    if save_dir is None:
        save_dir = os.path.join(SRC_DIR, "..", "runs_cats_dogs")
    os.makedirs(save_dir, exist_ok=True)

    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():

        for inputs, labels in data_loader:

            inputs = inputs.to(device)

            labels = labels.to(device)

            logits = model(inputs)   
                         # [B, 1]
            probs = torch.sigmoid(logits)         # [B, 1] → probabilities

            preds = (probs > 0.5).long().view(-1).cpu().numpy()
            probs = probs.view(-1).cpu().numpy()

            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels.view(-1).cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # ---------------- 1. Basic metrics ----------------
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    print(f"\nAccuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}\n")

    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=["cat", "dog"]))

    # ---------------- 2. Confusion Matrix ----------------
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["cat", "dog"])
    ax.set_yticklabels(["cat", "dog"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # numbers inside the cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    plt.colorbar(im)
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"\nConfusion matrix figure saved to: {cm_path}")

    # ---------------- 3. Precision–Recall Curve ----------------
    precisions, recalls, _ = precision_recall_curve(all_labels, all_probs)

    plt.figure()
    plt.plot(recalls, precisions, label="PR Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.grid(True)
    pr_path = os.path.join(save_dir, "precision_recall_curve.png")
    plt.savefig(pr_path, dpi=200)
    plt.close()
    print(f"Precision–Recall curve saved to: {pr_path}")

    # ---------------- 4. ROC Curve + AUC ----------------
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    auc = roc_auc_score(all_labels, all_probs)
    print(f"\nROC-AUC: {auc:.4f}")

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    roc_path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=200)
    plt.close()
    print(f"ROC curve saved to: {roc_path}")

    # ---------------- 5. Accuracy & F1 vs Threshold ----------------
    thresholds_grid = np.linspace(0.0, 1.0, 101)
    acc_list = []
    f1_list = []

    for thr in thresholds_grid:
        preds_thr = (all_probs > thr).astype(int)
        acc_list.append(accuracy_score(all_labels, preds_thr))
        try:
            f1_list.append(f1_score(all_labels, preds_thr))
        except ValueError:
            f1_list.append(0.0)

    plt.figure()
    plt.plot(thresholds_grid, acc_list, label="Accuracy")
    plt.plot(thresholds_grid, f1_list, label="F1-score")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Accuracy & F1 vs Threshold")
    plt.legend()
    plt.grid(True)
    tf_path = os.path.join(save_dir, "acc_f1_vs_threshold.png")
    plt.savefig(tf_path, dpi=200)
    plt.close()
    print(f"Accuracy/F1 vs threshold curve saved to: {tf_path}")


if __name__ == "__main__":
    # ---------------- Device ----------------
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Using device:", device)

  
    use_resnet = True   # <- match train.py

    # ---------------- Load model ----------------
    models_dir = os.path.join(SRC_DIR, "..", "models")
    load_path = os.path.join(models_dir, "best_model.pth")
    print("Loading model from:", load_path)

    if use_resnet:
        # same arch as training, but no need to download weights again
        model = get_resnet18_binary(pretrained=False, freeze_backbone=True)
    else:
        model = CatDogCNN()

    state_dict = torch.load(load_path, map_location=device)
    model.load_state_dict(state_dict)

    # ---------------- Build DataLoader ----------------
    data_root = os.path.join(SRC_DIR, "..", "data", "training_set")

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(root=data_root, transform=transform)
    print("Total samples for evaluation:", len(dataset))
    print("Class mapping:", dataset.class_to_idx)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        shuffle=False
    )

    # ---------------- Run evaluation ----------------
    runs_dir = os.path.join(SRC_DIR, "..", "runs_cats_dogs")
    evaluate(model, data_loader, device=device, save_dir=runs_dir)

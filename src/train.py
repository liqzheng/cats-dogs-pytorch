# src/train.py
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt   # for plotting loss curves

# 1. Ensure we can import model.py from the same directory
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from model import CatDogCNN, get_resnet18_binary  # 


def main():
    """
    Main training script for the Cat–Dog binary classifier.
    Loads data, trains the model (custom CNN or ResNet18),
    saves the best model weights, and plots training/validation loss curves.
    """

    # 2. Select the computing device
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Using device:", device)

    # ------------ 2.1 Choose model type (switch) ------------
    use_resnet = True   # <---- 想用 ResNet18 就 True；想用自己 CNN 就 False

    if use_resnet:
        print("Using ResNet18 (pretrained, frozen backbone).")
        model = get_resnet18_binary(pretrained=True, freeze_backbone=True).to(device)
    else:
        print("Using custom CNN.")
        model = CatDogCNN().to(device)

    # 3. Dataset path
    data_root = os.path.join(SRC_DIR, "..", "data", "training_set")

    # 3.1 Basic preprocessing + light augmentation
    # 有助于泛化
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])

    # Expected ImageFolder structure:
    #   training_set/
    #       ├── cats/
    #       └── dogs/
    full_dataset = datasets.ImageFolder(root=data_root, transform=transform)
    print("Total samples:", len(full_dataset))
    print("Class mapping:", full_dataset.class_to_idx)

    # 4. 80% training, 20% validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False
    )

    # 5. Loss & optimizer
    criterion = nn.BCEWithLogitsLoss()

    # weight_decay 
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-2,
        weight_decay=1e-4,
    )

    # ========【修改 1：设置最大 epoch 数 + Early Stopping 参数】========
    num_epochs = 30 # 最大训练轮数（允许训练到 30，实际会因为 Early Stopping 提前结束）

    patience = 8            # Early Stopping 容忍多少个 epoch 验证集不提升
    patience_counter = 0       # 连续“没提升”的次数计数器
    # ================================================================

    best_val_loss = float("inf")
    models_dir = os.path.join(SRC_DIR, "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, "best_model.pth")

    train_losses = []
    val_losses = []

    # 6. Training loop
    for epoch in range(num_epochs):
        # -------- TRAIN --------
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.view(-1, 1).float().to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)

        # -------- VALIDATE --------
        model.eval()
        val_running_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.view(-1, 1).float().to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * inputs.size(0)

        epoch_val_loss = val_running_loss / len(val_loader.dataset)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {epoch_train_loss:.4f}  "
            f"Val Loss: {epoch_val_loss:.4f}"
        )

        # ========【修改 2：加入 Early Stopping 逻辑】========
        if epoch_val_loss < best_val_loss:
            # 验证集 loss 变小 → 有提升
            best_val_loss = epoch_val_loss
            patience_counter = 0  # 清零计数器
            torch.save(model.state_dict(), save_path)
            print(f"  -> Best model saved to {save_path}")
        else:
            # 验证集 loss 没有提升
            patience_counter += 1
            print(f"  -> No improvement for {patience_counter} epoch(s).")

            if patience_counter >= patience:
                print("⛔ Early stopping triggered. Stop training.")
                break
        # ====================================================

    # 7. Plot loss curves
    runs_dir = os.path.join(SRC_DIR, "..", "runs_cats_dogs")
    os.makedirs(runs_dir, exist_ok=True)
    curves_path = os.path.join(runs_dir, "curves.png")

    # ========【修改 3：用实际训练到的 epoch 数画图】========
    epochs = range(1, len(train_losses) + 1)
    # ====================================================
    plt.figure()
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(curves_path, dpi=200)
    plt.close()
    print(f"Loss curves saved to {curves_path}")


if __name__ == "__main__":
    main()

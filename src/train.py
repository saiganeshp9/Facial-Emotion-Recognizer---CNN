import torch
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os


def train(
    model,
    train_loader,
    val_loader,
    device,
    class_weights,
    epochs=15,
    save_path="outputs/models/step5_cnn.pth"
):
    # ================= LOSS =================
    if class_weights is not None:
        criterion = torch.nn.CrossEntropyLoss(
            weight=class_weights.to(device)
        )
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # ================= OPTIMIZER =================
    # Adam is REQUIRED and best suited here
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    # ================= LR SCHEDULER =================
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",      # because we monitor validation accuracy
        factor=0.5,
        patience=2
    )

    history = {
        "train_loss": [],
        "val_acc": []
    }

    best_val_acc = 0.0

    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch+1}/{epochs} =====")

        # ================= TRAIN =================
        model.train()
        total_loss = 0.0

        for images, labels in tqdm(
            train_loader, desc="Training"
        ):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        history["train_loss"].append(avg_loss)

        # ================= VALIDATION =================
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100.0 * correct / total
        history["val_acc"].append(val_acc)

        # ================= SCHEDULER =================
        scheduler.step(val_acc)

        # ================= SAVE BEST MODEL =================
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            # 🔒 Ensure directory exists
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

            print("✅ Best model saved")

        print(
            f"Train Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"Best Val Acc: {best_val_acc:.2f}%"
        )

    return history

# import torch
# from tqdm import tqdm

# def train(model, train_loader, val_loader, device, epochs=5):
#     criterion = torch.nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

#     history = {
#         "train_loss": [],
#         "val_acc": []
#     }

#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0

#         for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
#             images, labels = images.to(device), labels.to(device)

#             optimizer.zero_grad()
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item()

#         avg_loss = total_loss / len(train_loader)
#         history["train_loss"].append(avg_loss)

#         # Validation
#         model.eval()
#         correct, total = 0, 0
#         with torch.no_grad():
#             for images, labels in val_loader:
#                 images, labels = images.to(device), labels.to(device)
#                 preds = model(images).argmax(1)
#                 correct += (preds == labels).sum().item()
#                 total += labels.size(0)

#         acc = 100 * correct / total
#         history["val_acc"].append(acc)

#         print(f"Loss: {avg_loss:.4f} | Val Acc: {acc:.2f}%")

#     return history

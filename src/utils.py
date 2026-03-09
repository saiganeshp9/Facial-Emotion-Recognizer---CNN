import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------
# Compute class weights
# ----------------------------------------
def compute_class_weights(dataset, num_classes):
    labels = []

    for _, label in dataset:
        labels.append(label.item())

    labels = np.array(labels)
    class_counts = np.bincount(labels, minlength=num_classes)

    weights = 1.0 / class_counts
    weights = weights / weights.sum()

    return torch.tensor(weights, dtype=torch.float32)


# ----------------------------------------
# Save model + history + plots
# ----------------------------------------
def save_model(model, history, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(output_dir, "model.pth")
    torch.save(model.state_dict(), model_path)

    # Save history
    history_path = os.path.join(output_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f)

    # Plot metrics
    plot_metrics(history, output_dir)

    print(f"✅ Model, history & plots saved in {output_dir}")


# ----------------------------------------
# Plot loss & accuracy
# ----------------------------------------
def plot_metrics(history, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    # ---- Training Loss ----
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()

    # ---- Validation Accuracy ----
    plt.figure()
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"))
    plt.close()


# ----------------------------------------
# Compare two models
# ----------------------------------------
def plot_comparison(hist1, hist2, label1="Model-1", label2="Model-2"):
    epochs1 = range(1, len(hist1["val_acc"]) + 1)
    epochs2 = range(1, len(hist2["val_acc"]) + 1)

    plt.figure()
    plt.plot(epochs1, hist1["val_acc"], label=label1)
    plt.plot(epochs2, hist2["val_acc"], label=label2)
    plt.xlabel("Epochs")
    plt.ylabel("Validation Accuracy (%)")
    plt.title("Model Comparison")
    plt.legend()
    plt.grid()
    plt.show()

# import os
# import json
# import torch
# import matplotlib.pyplot as plt

# def save_model(model, history, output_dir):
#     os.makedirs(output_dir, exist_ok=True)

#     torch.save(model.state_dict(), f"{output_dir}/model.pth")

#     with open(f"{output_dir}/metrics.json", "w") as f:
#         json.dump(history, f)

# def plot_comparison(basic, step3):
#     epochs = range(1, len(basic["train_loss"]) + 1)

#     plt.figure(figsize=(12, 5))

#     # Loss
#     plt.subplot(1, 2, 1)
#     plt.plot(epochs, basic["train_loss"], label="Basic CNN")
#     plt.plot(epochs, step3["train_loss"], label="Step-3 CNN")
#     plt.title("Training Loss")
#     plt.legend()

#     # Accuracy
#     plt.subplot(1, 2, 2)
#     plt.plot(epochs, basic["val_acc"], label="Basic CNN")
#     plt.plot(epochs, step3["val_acc"], label="Step-3 CNN")
#     plt.title("Validation Accuracy")
#     plt.legend()

#     plt.show()

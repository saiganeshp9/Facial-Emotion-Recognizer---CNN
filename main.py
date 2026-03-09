import torch
from torch.utils.data import DataLoader

from src.dataset import FERDataset
from src.train import train
from src.utils import save_model, plot_comparison, compute_class_weights

from models.basic_cnn import BasicCNN
from models.step3_cnn import Step3CNN
from models.step4_cnn import Step4CNN
from models.step5_cnn import Step5CNN

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- DATASETS ----------------
train_ds = FERDataset("train")
val_ds = FERDataset("validation")   # ✅ FIXED (was "test")

# ---------------- DATALOADERS ----------------
train_loader = DataLoader(
    train_ds,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_ds,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# ---------------- CLASS WEIGHTS (FOR STEP-5) ----------------
class_weights = torch.tensor([
    1.0713,  # Angry   ↑
    3.0648,  # Disgust
    1.0006,  # Fear    ↑
    0.7552,  # Happy   ↓ (usually dominant)
    0.9185,  # Sad     ↑
    1.1318,  # Surprise
    0.9095   # Neutral
])

# ============================
# BASIC CNN
# ============================
# basic_model = BasicCNN().to(device)
# basic_hist = train(basic_model, train_loader, val_loader, device)
# save_model(basic_model, basic_hist, "outputs/basic")

# ============================
# STEP-3 CNN
# ============================
# step3_model = Step3CNN().to(device)
# step3_hist = train(step3_model, train_loader, val_loader, device)
# save_model(step3_model, step3_hist, "outputs/step3")

# ============================
# STEP-4 CNN
# ============================
# step4_model = Step4CNN().to(device)
# step4_hist = train(step4_model, train_loader, val_loader, device)
# save_model(step4_model, step4_hist, "outputs/step4")

# ============================
# STEP-5 CNN (ACTIVE)
# ============================
def main():
    # ---- all your existing code here ----
    step5_model = Step5CNN().to(device)

    step5_hist = train(
        model=step5_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        class_weights=class_weights,
        epochs=15,
        save_path="outputs/step5/model.pth"
    )

    save_model(step5_model, step5_hist, "outputs/step5")


if __name__ == "__main__":
    main()
# ============================
# COMPARISON (OPTIONAL)
# ============================
# plot_comparison(basic_hist, step3_hist)
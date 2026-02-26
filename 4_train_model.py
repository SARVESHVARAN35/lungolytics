import numpy as np
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import random

# ── Paths (GPU system) ─────────────────────────────────────
BASE_DIR     = r"F:\lytics\lung-cancer-detection-main"
CUBE_DIR     = os.path.join(BASE_DIR, "dataset", "cubes")
CLINICAL_CSV = os.path.join(BASE_DIR, "dataset", "clinical.csv")
LABELS_CSV   = os.path.join(BASE_DIR, "dataset", "labels.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "lung_cancer_model.pth")
SCALER_PATH  = os.path.join(BASE_DIR, "scaler.pkl")

# ── Reproducibility ────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ── Device setup ───────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Load data ──────────────────────────────────────────────
print("\nLoading data...")
clinical = pd.read_csv(CLINICAL_CSV)
labels   = pd.read_csv(LABELS_CSV)

images = []
for i in range(len(labels)):
    cube = np.load(os.path.join(CUBE_DIR, f"nodule_{i}.npy"))
    images.append(cube)

X_images   = np.array(images, dtype=np.float32)
X_images   = np.expand_dims(X_images, axis=1)       # (N, 1, 64, 64)
X_clinical = clinical.values.astype(np.float32)
y          = labels.values.flatten().astype(int)

print(f"Images:   {X_images.shape}")
print(f"Clinical: {X_clinical.shape}")
print(f"Labels:   {y.shape} | Malignant: {y.sum()} | Benign: {len(y)-y.sum()}")

# ── Normalize clinical features ────────────────────────────
print("\nNormalizing clinical features...")
scaler     = StandardScaler()
X_clinical = scaler.fit_transform(X_clinical)
joblib.dump(scaler, SCALER_PATH)
print(f"Scaler saved to {SCALER_PATH}")

# ── Train/test split ───────────────────────────────────────
print("\nSplitting data...")
X_img_train, X_img_test, X_clin_train, X_clin_test, y_train, y_test = train_test_split(
    X_images, X_clinical, y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)
print(f"Train: {len(y_train)} | Test: {len(y_test)}")
print(f"Train — Malignant: {y_train.sum()} | Benign: {len(y_train)-y_train.sum()}")
print(f"Test  — Malignant: {y_test.sum()}  | Benign: {len(y_test)-y_test.sum()}")

# ── Custom Dataset with augmentation ──────────────────────
class NoduleDataset(Dataset):
    """
    Custom dataset with optional augmentation.
    Augmentation applied ONLY during training, never testing.
    Augmentations: horizontal flip, vertical flip, 90-degree rotations.
    These are safe for medical nodule images — nodules look the same
    from any direction.
    """
    def __init__(self, images, clinical, labels, augment=False):
        self.images   = images
        self.clinical = clinical
        self.labels   = labels
        self.augment  = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img  = self.images[idx].copy()    # (1, 64, 64)
        clin = self.clinical[idx]
        lbl  = self.labels[idx]

        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                img = np.flip(img, axis=2).copy()
            # Random vertical flip
            if random.random() > 0.5:
                img = np.flip(img, axis=1).copy()
            # Random 90-degree rotation
            k = random.randint(0, 3)
            if k > 0:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()

        return (
            torch.tensor(img,  dtype=torch.float32),
            torch.tensor(clin, dtype=torch.float32),
            torch.tensor(lbl,  dtype=torch.long)
        )

# ── DataLoaders ────────────────────────────────────────────
BATCH_SIZE = 16

train_dataset = NoduleDataset(X_img_train, X_clin_train, y_train, augment=True)
test_dataset  = NoduleDataset(X_img_test,  X_clin_test,  y_test,  augment=False)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"\nBatch size: {BATCH_SIZE} | Train batches: {len(train_loader)}")

# ── Class weights ──────────────────────────────────────────
class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
weights       = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"Class weights — Benign: {class_weights[0]:.3f} | Malignant: {class_weights[1]:.3f}")

# ── Model definition ───────────────────────────────────────
class MultiModalCNN(nn.Module):
    def __init__(self):
        super(MultiModalCNN, self).__init__()

        # Stream 1 — Image CNN (3 conv layers + BatchNorm)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 64 -> 32

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 32 -> 16

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 16 -> 8
        )
        self.flatten = nn.Flatten()

        # Image feature projection
        self.fc_image = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # Stream 2 — Clinical features
        self.fc_clinical = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # Fusion + classification
        self.fc_combined = nn.Sequential(
            nn.Linear(128 + 16, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, img, clin):
        img_feat  = self.cnn(img)
        img_feat  = self.flatten(img_feat)
        img_feat  = self.fc_image(img_feat)
        clin_feat = self.fc_clinical(clin)
        combined  = torch.cat((img_feat, clin_feat), dim=1)
        return self.fc_combined(combined)

# ── Build model ────────────────────────────────────────────
print("\nBuilding model...")
model     = MultiModalCNN().to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

# Adam with L2 weight decay — penalizes large weights, reduces overfitting
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# ReduceLROnPlateau — cuts LR when val loss stops improving (adaptive)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=8, factor=0.5, verbose=True
)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# ── Training with early stopping ───────────────────────────
EPOCHS        = 100
PATIENCE      = 15
best_val_loss = float('inf')
patience_ctr  = 0
best_epoch    = 0

print(f"\nTraining for up to {EPOCHS} epochs (early stopping patience={PATIENCE})...\n")

# Move test tensors to device once
X_img_test_t  = torch.tensor(X_img_test,  dtype=torch.float32).to(device)
X_clin_test_t = torch.tensor(X_clin_test, dtype=torch.float32).to(device)
y_test_t      = torch.tensor(y_test,      dtype=torch.long).to(device)

for epoch in range(EPOCHS):
    # ── Train ──────────────────────────────────────────────
    model.train()
    epoch_loss = 0.0

    for batch_imgs, batch_clin, batch_labels in train_loader:
        batch_imgs   = batch_imgs.to(device)
        batch_clin   = batch_clin.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()
        outputs = model(batch_imgs, batch_clin)
        loss    = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_train_loss = epoch_loss / len(train_loader)

    # ── Validate ───────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        val_outputs  = model(X_img_test_t, X_clin_test_t)
        val_loss     = criterion(val_outputs, y_test_t).item()
        _, val_preds = torch.max(val_outputs, 1)
        val_acc      = (val_preds == y_test_t).float().mean().item()

    # Step scheduler based on val loss
    scheduler.step(val_loss)

    # Print every 5 epochs
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc*100:.2f}%", end="")

    # Save best model by val loss
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch    = epoch + 1
        patience_ctr  = 0
        torch.save(model.state_dict(), MODEL_PATH)
        if (epoch + 1) % 5 == 0:
            print(" <- best saved", end="")
    else:
        patience_ctr += 1

    if (epoch + 1) % 5 == 0:
        print()

    # Early stopping
    if patience_ctr >= PATIENCE:
        print(f"\nEarly stopping triggered at epoch {epoch+1} "
              f"(no improvement for {PATIENCE} epochs)")
        break

print(f"\nBest model was at epoch {best_epoch} with val loss {best_val_loss:.4f}")

# ── Final evaluation ───────────────────────────────────────
print("\nFinal Evaluation (loading best model)...")
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

with torch.no_grad():
    outputs      = model(X_img_test_t, X_clin_test_t)
    _, predicted = torch.max(outputs, 1)

predicted_cpu = predicted.cpu().numpy()
accuracy      = (predicted_cpu == y_test).mean()

print(f"\nTest Accuracy: {accuracy*100:.2f}%")
print(f"\nDetailed Report:")
print(classification_report(y_test, predicted_cpu,
                             target_names=["Benign", "Malignant"],
                             zero_division=0))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, predicted_cpu)
print(f"                 Predicted Benign  Predicted Malignant")
print(f"Actual Benign       {cm[0][0]:^10}        {cm[0][1]:^10}")
print(f"Actual Malignant    {cm[1][0]:^10}        {cm[1][1]:^10}")

print(f"\nModel saved:  {MODEL_PATH}")
print(f"Scaler saved: {SCALER_PATH}")
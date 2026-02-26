"""
Module 7 — 3-Stream Fusion Model
=================================
PURPOSE: Train a 3-stream fusion model that combines:
  Stream 1 — Nodule image (2D CNN, same architecture as module 4)
  Stream 2 — Nodule clinical features (subtlety, spiculation, margin, texture)
  Stream 3 — Patient demographics (age, smoking, family history, symptom score)
             NOTE: demographics are SIMULATED — LIDC-IDRI has no patient metadata.
             Academic justification: demonstrates multimodal fusion architecture.
             Real clinical deployment would use actual patient records.

ARCHITECTURE RULE: Stream 1 + Stream 2 must exactly match module 4 (MultiModalCNN).
                   Stream 3 adds the new demographic pathway.
                   Any mismatch with module 4 causes wrong predictions in module 8.

SAVES:
  lung_cancer_fusion_model.pth  — best model weights (by val loss)
  fusion_scaler_clinical.pkl    — StandardScaler for nodule clinical features
  fusion_scaler_patient.pkl     — StandardScaler for patient demographic features
"""

import numpy as np
import os
import joblib
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ── Device setup ───────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Paths ──────────────────────────────────────────────────
BASE_DIR      = r"F:\lytics\lung-cancer-detection-main"
CUBE_DIR      = os.path.join(BASE_DIR, "dataset", "cubes")
CLINICAL_CSV  = os.path.join(BASE_DIR, "dataset", "clinical.csv")
LABELS_CSV    = os.path.join(BASE_DIR, "dataset", "labels.csv")
MODEL_PATH    = os.path.join(BASE_DIR, "lung_cancer_fusion_model.pth")
SCALER_CLIN   = os.path.join(BASE_DIR, "fusion_scaler_clinical.pkl")
SCALER_PAT    = os.path.join(BASE_DIR, "fusion_scaler_patient.pkl")

# ── Hyperparameters ────────────────────────────────────────
BATCH_SIZE        = 16
MAX_EPOCHS        = 100
EARLY_STOP_PAT    = 15   # stop if val loss doesn't improve for 15 epochs
LR                = 0.001
WEIGHT_DECAY      = 1e-4
SCHEDULER_PAT     = 8    # ReduceLROnPlateau patience
SCHEDULER_FACTOR  = 0.5


# ══════════════════════════════════════════════════════════
# 1. Dataset with augmentation
# ══════════════════════════════════════════════════════════
class FusionDataset(Dataset):
    """
    Dataset for 3-stream fusion model.
    Applies flip + rotate augmentation on training split only.
    Matches NoduleDataset augmentation from module 4.
    """
    def __init__(self, images, clinical, patient, labels, augment=False):
        self.images   = images    # (N, 1, 64, 64) float32
        self.clinical = clinical  # (N, 4) float32 — scaled
        self.patient  = patient   # (N, 4) float32 — scaled
        self.labels   = labels    # (N,) int
        self.augment  = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img  = self.images[idx].copy()   # (1, 64, 64)
        clin = self.clinical[idx]
        pat  = self.patient[idx]
        lbl  = self.labels[idx]

        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=2).copy()
            # Random vertical flip
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=1).copy()
            # Random 90-degree rotation
            k = np.random.randint(0, 4)
            img = np.rot90(img, k=k, axes=(1, 2)).copy()

        return (
            torch.tensor(img,  dtype=torch.float32),
            torch.tensor(clin, dtype=torch.float32),
            torch.tensor(pat,  dtype=torch.float32),
            torch.tensor(lbl,  dtype=torch.long)
        )


# ══════════════════════════════════════════════════════════
# 2. 3-Stream Fusion Model
# ══════════════════════════════════════════════════════════
class FusionModel(nn.Module):
    """
    3-stream multimodal fusion model.

    Stream 1 (Image CNN) — IDENTICAL to MultiModalCNN in module 4.
      Must stay in sync. Any change here requires retraining module 4.

    Stream 2 (Nodule Clinical) — IDENTICAL to module 4 fc_clinical.
      Inputs: subtlety, spiculation, margin, texture (4 features, scaled)

    Stream 3 (Patient Demographics) — NEW stream added in module 7.
      Inputs: age, smoking, family_history, symptom_score (4 features, scaled)
      Simulated for LIDC-IDRI (no real demographics available).

    Fusion: concat(128 + 16 + 8 = 152) → classification layers
    """
    def __init__(self):
        super(FusionModel, self).__init__()

        # ── Stream 1: Image CNN (matches module 4 exactly) ──
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),   # 64→64
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 64→32

            nn.Conv2d(16, 32, 3, padding=1),  # 32→32
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 32→16

            nn.Conv2d(32, 64, 3, padding=1),  # 16→16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)                    # 16→8
        )
        self.flatten = nn.Flatten()

        # 64 channels * 8 * 8 = 4096 → 128 (matches module 4)
        self.fc_image = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # ── Stream 2: Nodule clinical (matches module 4 exactly) ──
        self.fc_clinical = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # ── Stream 3: Patient demographics (new in module 7) ──
        self.fc_patient = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        # ── Fusion: 128 + 16 + 8 = 152 ────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(152, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, img, clin, patient):
        img_feat  = self.fc_image(self.flatten(self.cnn(img)))
        clin_feat = self.fc_clinical(clin)
        pat_feat  = self.fc_patient(patient)
        combined  = torch.cat((img_feat, clin_feat, pat_feat), dim=1)
        return self.fusion(combined)


# ══════════════════════════════════════════════════════════
# 3. Load data
# ══════════════════════════════════════════════════════════
print("\nLoading data...")
clinical_df = pd.read_csv(CLINICAL_CSV)
labels_df   = pd.read_csv(LABELS_CSV)
n_samples   = len(labels_df)

images = []
for i in range(n_samples):
    cube = np.load(os.path.join(CUBE_DIR, f"nodule_{i}.npy"))
    images.append(cube)

X_images   = np.expand_dims(np.array(images, dtype=np.float32), axis=1)  # (N,1,64,64)
X_clinical = clinical_df.values.astype(np.float32)
y          = labels_df.values.flatten().astype(int)

print(f"Images:   {X_images.shape}")
print(f"Clinical: {X_clinical.shape}")
print(f"Labels:   {y.shape} | Malignant: {sum(y)} | Benign: {len(y)-sum(y)}")


# ══════════════════════════════════════════════════════════
# 4. Simulate patient demographics
# ══════════════════════════════════════════════════════════
# LIDC-IDRI has no patient demographics — simulated from realistic distributions.
# Academic justification: demonstrates multimodal architecture.
# Real deployment would use EHR/clinical records instead.
np.random.seed(42)
patient_features = np.column_stack([
    np.random.randint(40, 80, n_samples).astype(np.float32),  # age (years)
    np.random.randint(0, 2,  n_samples).astype(np.float32),   # smoking (0/1)
    np.random.randint(0, 2,  n_samples).astype(np.float32),   # family history (0/1)
    np.random.randint(1, 6,  n_samples).astype(np.float32)    # symptom score (1-5)
])
print(f"Patient features: {patient_features.shape} (simulated)")


# ══════════════════════════════════════════════════════════
# 5. Scale features and save scalers
# ══════════════════════════════════════════════════════════
scaler_clin = StandardScaler()
scaler_pat  = StandardScaler()
X_clinical_scaled  = scaler_clin.fit_transform(X_clinical)
patient_scaled     = scaler_pat.fit_transform(patient_features)

# Save both scalers — required for module 8 inference
joblib.dump(scaler_clin, SCALER_CLIN)
joblib.dump(scaler_pat,  SCALER_PAT)
print(f"Scalers saved: {SCALER_CLIN}")
print(f"              {SCALER_PAT}")


# ══════════════════════════════════════════════════════════
# 6. Train/test split
# ══════════════════════════════════════════════════════════
(X_img_train, X_img_test,
 X_clin_train, X_clin_test,
 X_pat_train,  X_pat_test,
 y_train,      y_test) = train_test_split(
    X_images, X_clinical_scaled, patient_scaled, y,
    test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(y_train)} | Test: {len(y_test)}")
print(f"Train — Malignant: {sum(y_train)} | Benign: {len(y_train)-sum(y_train)}")
print(f"Test  — Malignant: {sum(y_test)}  | Benign: {len(y_test)-sum(y_test)}")

# DataLoaders with augmentation on train only
train_dataset = FusionDataset(X_img_train, X_clin_train, X_pat_train, y_train, augment=True)
test_dataset  = FusionDataset(X_img_test,  X_clin_test,  X_pat_test,  y_test,  augment=False)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ══════════════════════════════════════════════════════════
# 7. Class weights
# ══════════════════════════════════════════════════════════
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"\nClass weights: Benign={weights[0]:.3f} | Malignant={weights[1]:.3f}")


# ══════════════════════════════════════════════════════════
# 8. Model, optimizer, scheduler
# ══════════════════════════════════════════════════════════
model     = FusionModel().to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=SCHEDULER_PAT, factor=SCHEDULER_FACTOR, verbose=True
)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters: {total_params:,}")


# ══════════════════════════════════════════════════════════
# 9. Training loop with early stopping
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Training started...")
print("="*60)

best_val_loss    = float('inf')
epochs_no_improve = 0

for epoch in range(1, MAX_EPOCHS + 1):

    # ── Train ──────────────────────────────────────────────
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total   = 0

    for imgs, clins, pats, lbls in train_loader:
        imgs  = imgs.to(device)
        clins = clins.to(device)
        pats  = pats.to(device)
        lbls  = lbls.to(device)

        optimizer.zero_grad()
        outputs = model(imgs, clins, pats)
        loss    = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item() * len(lbls)
        _, predicted   = torch.max(outputs, 1)
        train_correct += (predicted == lbls).sum().item()
        train_total   += len(lbls)

    avg_train_loss = train_loss / train_total
    train_acc      = train_correct / train_total

    # ── Validate ───────────────────────────────────────────
    model.eval()
    val_loss    = 0.0
    val_correct = 0
    val_total   = 0

    with torch.no_grad():
        for imgs, clins, pats, lbls in test_loader:
            imgs  = imgs.to(device)
            clins = clins.to(device)
            pats  = pats.to(device)
            lbls  = lbls.to(device)

            outputs   = model(imgs, clins, pats)
            loss      = criterion(outputs, lbls)
            val_loss += loss.item() * len(lbls)
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == lbls).sum().item()
            val_total   += len(lbls)

    avg_val_loss = val_loss / val_total
    val_acc      = val_correct / val_total

    # ── Scheduler step ─────────────────────────────────────
    scheduler.step(avg_val_loss)

    # ── Log every epoch ────────────────────────────────────
    print(f"Epoch {epoch:3d}/{MAX_EPOCHS} | "
          f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc*100:.1f}% | "
          f"Val Loss: {avg_val_loss:.4f}   | Val Acc: {val_acc*100:.1f}%")

    # ── Save best model ────────────────────────────────────
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  ✓ Best model saved (val loss: {best_val_loss:.4f})")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= EARLY_STOP_PAT:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {EARLY_STOP_PAT} epochs)")
            break

print("\n" + "="*60)
print(f"Training complete. Best val loss: {best_val_loss:.4f}")
print("="*60)


# ══════════════════════════════════════════════════════════
# 10. Final evaluation
# ══════════════════════════════════════════════════════════
print("\n── Final Evaluation (best model) ──")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model.eval()

all_preds  = []
all_labels = []
all_probs  = []

with torch.no_grad():
    for imgs, clins, pats, lbls in test_loader:
        imgs  = imgs.to(device)
        clins = clins.to(device)
        pats  = pats.to(device)

        outputs = model(imgs, clins, pats)
        probs   = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(lbls.numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

accuracy = (all_preds == all_labels).mean()
print(f"\nTest Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds,
                             target_names=["Benign", "Malignant"]))
print("Confusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)
print(f"\n  True Negatives  (Benign correct):     {cm[0][0]}")
print(f"  False Positives (Benign → Malignant): {cm[0][1]}")
print(f"  False Negatives (Malignant → Benign): {cm[1][0]}")
print(f"  True Positives  (Malignant correct):  {cm[1][1]}")

benign_recall    = cm[0][0] / (cm[0][0] + cm[0][1]) if (cm[0][0]+cm[0][1]) > 0 else 0
malignant_recall = cm[1][1] / (cm[1][0] + cm[1][1]) if (cm[1][0]+cm[1][1]) > 0 else 0
print(f"\n  Benign Recall:    {benign_recall:.2f}")
print(f"  Malignant Recall: {malignant_recall:.2f}")

print(f"\nModel saved: {MODEL_PATH}")
print(f"Scalers saved: {SCALER_CLIN}")
print(f"               {SCALER_PAT}")
print("\nDone!")
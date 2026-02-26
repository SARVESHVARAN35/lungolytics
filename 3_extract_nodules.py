import pylidc as pl
import numpy as np
import os
import cv2
import pandas as pd
from scipy.ndimage import label, binary_fill_holes

# ── Paths ──────────────────────────────────────────────────
BASE_DIR = r"F:\lytics\lung-cancer-detection-main"
CUBE_DIR = os.path.join(BASE_DIR, "dataset", "cubes")
os.makedirs(CUBE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "dataset"), exist_ok=True)

# ── Checkpoint file — for crash recovery ──────────────────
CHECKPOINT_FILE = os.path.join(BASE_DIR, "dataset", "extraction_checkpoint.txt")

def get_last_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            return int(f.read().strip())
    return 0

def save_checkpoint(scan_idx):
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(str(scan_idx))

# ── Core functions ─────────────────────────────────────────
def segment_lung(volume):
    """
    Segment lung region from full CT volume.
    FIXED: uses np.bincount instead of list comprehension —
    won't freeze on complex scans.
    """
    binary = volume < -400
    labeled, num_features = label(binary)

    if num_features == 0:
        return np.ones_like(binary)  # fallback: use full volume

    # Fast component sizing using bincount
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background (index 0)

    if len(counts) < 3:
        return np.ones_like(binary)  # fallback: not enough components

    # Take top 2 largest components (left + right lung)
    top2 = np.argsort(counts)[-2:]
    lung_mask = np.isin(labeled, top2).astype(bool)
    lung_mask = binary_fill_holes(lung_mask)
    return lung_mask

def malignancy_label(nodule_cluster):
    """Average malignancy across ALL radiologists in the cluster."""
    scores = [ann.malignancy for ann in nodule_cluster]
    avg_score = np.mean(scores)
    return 1 if avg_score >= 3 else 0

def get_clinical_features(nodule_cluster):
    """Average clinical features across ALL radiologists."""
    subtlety    = np.mean([ann.subtlety    for ann in nodule_cluster])
    spiculation = np.mean([ann.spiculation for ann in nodule_cluster])
    margin      = np.mean([ann.margin      for ann in nodule_cluster])
    texture     = np.mean([ann.texture     for ann in nodule_cluster])
    return [subtlety, spiculation, margin, texture]

def preprocess_slice(slice_2d):
    """Clip HU values, normalize, resize to 64x64."""
    slice_2d = np.clip(slice_2d, -1000, 400)
    slice_2d = (slice_2d + 1000) / 1400.0
    slice_2d = cv2.resize(slice_2d.astype(np.float32), (64, 64))
    return slice_2d

def has_dicom_files(scan):
    """
    Check if DICOM files actually exist for this scan
    before attempting to load — avoids wasting time on
    patients we don't have downloaded.
    """
    patient_path = os.path.join(
        r"F:\lytics\patient files\manifest-1771922231069\LIDC-IDRI",
        scan.patient_id
    )
    return os.path.exists(patient_path)

# ── Main extraction loop ───────────────────────────────────
scans = pl.query(pl.Scan).all()
print(f"Total scans in database: {len(scans)}")

# Count how many we actually have locally
available = [s for s in scans if has_dicom_files(s)]
print(f"Scans available locally: {len(available)} (patients 0051-0100)")
print(f"Scans to skip (not downloaded): {len(scans) - len(available)}")

# Load existing data if resuming from checkpoint
clinical_rows = []
labels_list   = []
idx           = 0

start_from = get_last_checkpoint()
if start_from > 0:
    clinical_path = os.path.join(BASE_DIR, "dataset", "clinical.csv")
    labels_path   = os.path.join(BASE_DIR, "dataset", "labels.csv")
    if os.path.exists(clinical_path) and os.path.exists(labels_path):
        existing_clinical = pd.read_csv(clinical_path)
        existing_labels   = pd.read_csv(labels_path)
        clinical_rows = existing_clinical.values.tolist()
        labels_list   = existing_labels["label"].tolist()
        idx = len(labels_list)
        print(f"\nResuming from scan {start_from} | Already extracted: {idx} nodules")
    else:
        print("\nCheckpoint found but CSVs missing — starting fresh")
        start_from = 0
else:
    print("\nStarting fresh extraction...")

skipped_missing = 0
skipped_error   = 0
processed       = 0

for i, scan in enumerate(scans):

    # Skip already-processed scans (checkpoint resume)
    if i < start_from:
        continue

    # Skip patients we don't have downloaded — instantly, no error
    if not has_dicom_files(scan):
        skipped_missing += 1
        save_checkpoint(i + 1)
        continue

    # Try to load and process this scan
    try:
        print(f"  Processing scan {i} ({scan.patient_id})...", end=" ", flush=True)
        volume      = scan.to_volume(verbose=False)
        lung_mask   = segment_lung(volume)
        lung_volume = volume * lung_mask
        nodules     = scan.cluster_annotations()
        processed  += 1

        if len(nodules) == 0:
            print("No nodules found")
            save_checkpoint(i + 1)
            continue

        print(f"{len(nodules)} nodule cluster(s) found")

    except Exception as e:
        print(f"ERROR: {e}")
        skipped_error += 1
        save_checkpoint(i + 1)
        continue

    # Extract each nodule from this scan
    nodules_this_scan = 0
    for nodule_cluster in nodules:
        try:
            ann  = nodule_cluster[0]  # first annotation for bbox only
            bbox = ann.bbox()

            cube = lung_volume[
                bbox[0].start:bbox[0].stop,
                bbox[1].start:bbox[1].stop,
                bbox[2].start:bbox[2].stop
            ]

            # Skip empty or tiny cubes
            if cube.size == 0 or min(cube.shape) < 5:
                continue

            # Take center slice along z-axis
            z_center = cube.shape[2] // 2
            slice_2d = cube[:, :, z_center].astype(np.float32)
            slice_2d = preprocess_slice(slice_2d)

            # Save nodule image
            np.save(os.path.join(CUBE_DIR, f"nodule_{idx}.npy"), slice_2d)

            # Save averaged clinical features + label
            clinical_rows.append(get_clinical_features(nodule_cluster))
            labels_list.append(malignancy_label(nodule_cluster))
            idx += 1
            nodules_this_scan += 1

        except Exception as e:
            continue

    print(f"    -> Saved {nodules_this_scan} nodules from {scan.patient_id}")

    # Save checkpoint + CSVs after every scan
    clinical_df = pd.DataFrame(clinical_rows, columns=["subtlety", "spiculation", "margin", "texture"])
    labels_df   = pd.DataFrame(labels_list,   columns=["label"])
    clinical_df.to_csv(os.path.join(BASE_DIR, "dataset", "clinical.csv"), index=False)
    labels_df.to_csv(  os.path.join(BASE_DIR, "dataset", "labels.csv"),   index=False)
    save_checkpoint(i + 1)

# ── Final save + summary ───────────────────────────────────
clinical_df = pd.DataFrame(clinical_rows, columns=["subtlety", "spiculation", "margin", "texture"])
labels_df   = pd.DataFrame(labels_list,   columns=["label"])
clinical_df.to_csv(os.path.join(BASE_DIR, "dataset", "clinical.csv"), index=False)
labels_df.to_csv(  os.path.join(BASE_DIR, "dataset", "labels.csv"),   index=False)
save_checkpoint(len(scans))

print(f"\n{'='*50}")
print(f"EXTRACTION COMPLETE")
print(f"{'='*50}")
print(f"Scans processed successfully: {processed}")
print(f"Skipped (not downloaded):     {skipped_missing}")
print(f"Skipped (load errors):        {skipped_error}")
print(f"Total nodules extracted:      {idx}")
if len(labels_list) > 0:
    print(f"Malignant:                    {sum(labels_list)}")
    print(f"Benign:                       {len(labels_list) - sum(labels_list)}")
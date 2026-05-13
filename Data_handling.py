#%%
'Data handling'
# ============================================================
# Animal Sound Classification — CNN Pipeline
# ============================================================
# Run each cell in order in your Jupyter notebook
# Requirements: pip install librosa soundfile torch torchvision scikit-learn matplotlib seaborn
# ============================================================

# ── CELL 1: Imports & Config ─────────────────────────────────
import os
import random
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix

# ── CONFIG (change these if needed) ──
DATASET_ROOT  = Path("./dataset")          # folder containing audio/ and labels.csv
CSV_PATH      = DATASET_ROOT / "labels.csv"

SAMPLE_RATE   = 22050    # Hz — resample all clips to this
DURATION      = 4        # seconds — pad/trim all clips to this length
N_MELS        = 128      # mel filterbanks
HOP_LENGTH    = 512
N_FFT         = 2048

BATCH_SIZE    = 32
EPOCHS        = 30
LEARNING_RATE = 1e-3
SEED          = 42

DEVICE = torch.device("mps" if torch.backends.mps.is_available()   # Apple Silicon
                       else "cuda" if torch.cuda.is_available()
                       else "cpu")
print(f"Using device: {DEVICE}")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── CELL 2: Dataset Class ────────────────────────────────────

class AnimalSoundDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, label2idx: dict,
                 sr=SAMPLE_RATE, duration=DURATION, augment=False):
        self.df        = df.reset_index(drop=True)
        self.root      = root
        self.label2idx = label2idx
        self.sr        = sr
        self.length    = sr * duration
        self.augment   = augment

    def __len__(self):
        return len(self.df)

    def _load_audio(self, path: Path) -> np.ndarray:
        try:
            y, sr = librosa.load(str(path), sr=self.sr, mono=True, duration=DURATION + 0.5)
        except Exception:
            return np.zeros(self.length, dtype=np.float32)

        # Pad or trim to fixed length
        if len(y) < self.length:
            y = np.pad(y, (0, self.length - len(y)))
        else:
            y = y[:self.length]
        return y.astype(np.float32)

    def _to_mel(self, y: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        # Normalise to [-1, 1]
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
        return mel_db.astype(np.float32)

    def _time_mask(self, mel: np.ndarray, max_width=20) -> np.ndarray:
        """SpecAugment: zero out a random time band."""
        t = mel.shape[1]
        width = random.randint(0, max_width)
        start = random.randint(0, max(0, t - width))
        mel[:, start:start + width] = mel.min()
        return mel

    def _freq_mask(self, mel: np.ndarray, max_width=20) -> np.ndarray:
        """SpecAugment: zero out a random frequency band."""
        f = mel.shape[0]
        width = random.randint(0, max_width)
        start = random.randint(0, max(0, f - width))
        mel[start:start + width, :] = mel.min()
        return mel

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        path = self.root / row["filename"]
        y    = self._load_audio(path)
        mel  = self._to_mel(y)

        # SpecAugment on training data
        if self.augment:
            if random.random() < 0.5:
                mel = self._time_mask(mel)
            if random.random() < 0.5:
                mel = self._freq_mask(mel)

        # Shape: (1, N_MELS, T) — single channel for CNN
        mel_tensor = torch.tensor(mel).unsqueeze(0)
        label      = torch.tensor(self.label2idx[row["label"]], dtype=torch.long)
        return mel_tensor, label


# ── CELL 3: Load CSV & Create DataLoaders ────────────────────

df = pd.read_csv(CSV_PATH)
print(f"Total rows: {len(df)}")
print(df["label"].value_counts())

# Build label mapping (sorted for reproducibility)
classes   = sorted(df["label"].unique())
label2idx = {l: i for i, l in enumerate(classes)}
idx2label = {i: l for l, i in label2idx.items()}
NUM_CLASSES = len(classes)
print(f"\nClasses ({NUM_CLASSES}): {classes}")

train_df = df[df["split"] == "train"]
test_df  = df[df["split"] == "test"]
print(f"Train: {len(train_df)}  |  Test: {len(test_df)}")

train_ds = AnimalSoundDataset(train_df, DATASET_ROOT, label2idx, augment=True)
test_ds  = AnimalSoundDataset(test_df,  DATASET_ROOT, label2idx, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=False)

# Quick sanity check — plot one spectrogram per class
fig, axes = plt.subplots(2, 3, figsize=(15, 6))
shown = {}
for mel, label in train_ds:
    lname = idx2label[label.item()]
    if lname not in shown:
        shown[lname] = mel.squeeze().numpy()
    if len(shown) == NUM_CLASSES:
        break

for ax, (lname, spec) in zip(axes.flat, shown.items()):
    ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(lname)
    ax.axis("off")
plt.suptitle("Sample Mel Spectrograms (one per class)", fontsize=14)
plt.tight_layout()
plt.savefig(DATASET_ROOT / "sample_spectrograms.png", dpi=100)
plt.show()
print("Saved: sample_spectrograms.png")


# ── CELL 4: CNN Model ────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=(2, 2)):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
            nn.Dropout2d(0.25),
        )
    def forward(self, x):
        return self.block(x)


class AnimalSoundCNN(nn.Module):
    """
    Input:  (B, 1, 128, T)  — mel spectrogram, single channel
    Output: (B, num_classes)
    """
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1,   32),   # -> (B, 32,  64, T/2)
            ConvBlock(32,  64),   # -> (B, 64,  32, T/4)
            ConvBlock(64,  128),  # -> (B, 128, 16, T/8)
            ConvBlock(128, 256),  # -> (B, 256,  8, T/16)
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))   # fixed size regardless of T
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


model = AnimalSoundCNN(NUM_CLASSES).to(DEVICE)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable parameters: {total_params:,}")


# ── CELL 5: Training Loop ────────────────────────────────────

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

best_val_acc = 0.0
best_model_path = DATASET_ROOT / "best_model.pt"

for epoch in range(1, EPOCHS + 1):
    # ── Train ──
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for mels, labels in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{EPOCHS} [train]"):
        mels, labels = mels.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(mels)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * mels.size(0)
        correct      += (out.argmax(1) == labels).sum().item()
        total        += mels.size(0)

    train_loss = running_loss / total
    train_acc  = correct / total

    # ── Validate ──
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for mels, labels in test_loader:
            mels, labels = mels.to(DEVICE), labels.to(DEVICE)
            out  = model(mels)
            loss = criterion(out, labels)
            running_loss += loss.item() * mels.size(0)
            correct      += (out.argmax(1) == labels).sum().item()
            total        += mels.size(0)

    val_loss = running_loss / total
    val_acc  = correct / total
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(f"  train_loss={train_loss:.4f}  train_acc={train_acc:.3f}"
          f"  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print(f"  *** New best model saved (val_acc={val_acc:.3f}) ***")

print(f"\nBest val accuracy: {best_val_acc:.3f}")


# ── CELL 6: Training Curves ──────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["train_loss"], label="train")
ax1.plot(history["val_loss"],   label="val")
ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend()

ax2.plot(history["train_acc"], label="train")
ax2.plot(history["val_acc"],   label="val")
ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()

plt.tight_layout()
plt.savefig(DATASET_ROOT / "training_curves.png", dpi=100)
plt.show()
print("Saved: training_curves.png")


# ── CELL 7: Evaluation — Classification Report + Confusion Matrix ──

# Load best checkpoint
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for mels, labels in test_loader:
        mels = mels.to(DEVICE)
        preds = model(mels).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=classes))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(DATASET_ROOT / "confusion_matrix.png", dpi=100)
plt.show()
print("Saved: confusion_matrix.png")


# ── CELL 8: Inference on a single file ──────────────────────

def predict(audio_path: str, model=model, label_map=idx2label) -> str:
    """Run inference on any .wav or .mp3 file."""
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=DURATION + 0.5)
    if len(y) < SAMPLE_RATE * DURATION:
        y = np.pad(y, (0, SAMPLE_RATE * DURATION - len(y)))
    else:
        y = y[:SAMPLE_RATE * DURATION]

    mel    = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH,
                                             n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
    tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred = label_map[probs.argmax()]
    for cls, p in zip(classes, probs):
        print(f"  {cls:<12} {p:.3f}  {'█' * int(p * 30)}")
    print(f"\n  → Predicted: {pred.upper()}  (confidence: {probs.max():.1%})")
    return pred 

# Example usage:
# predict("dataset/audio/cat/some_file.wav")
# %%

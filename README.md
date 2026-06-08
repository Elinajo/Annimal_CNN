# 🐾 Animal Sound Classification — CNN Pipeline

Deep learning project for **STS2012** that classifies animal sounds into 6 classes using a Convolutional Neural Network trained on mel spectrograms.

---

## Classes => I wanna change macaque to sheep and add hen/ chicken animal sounds still. 

| Class | Source | Real clips |
|---|---|---|
| 🐦 bird | YashNita + ESC-50 + AI hub | 4630 |
| 🐱 cat | YashNita + ESC-50 | 240 |
| 🐄 cow | YashNita + ESC-50 + AI hub | 4564 |
| 🐶 dog | YashNita + ESC-50 | 240 |
| 🐸 frog | YashNita + ESC-50 + AI hub | 1052 |
| chicken | AI hub | 940 |

Augmentation (pitch shift, time stretch, noise) is applied **only to the training set** to reach 1000 clips per class. The test set contains **real clips only** — no augmented clips, zero leakage.

---

## Project Structure

```
project/
  dataset/
    audio/
      bird/       *.wav
      cat/        *.wav
      cow/        *.wav
      dog/        *.wav
      frog/       *.wav
    labels.csv
    best_model.pt          ← saved after training
    confusion_matrix.png
    training_curves.png
    sample_spectrograms.png
  animal_sound_cnn.py      ← full notebook (all cells)
  compile_dataset.py       ← dataset builder (already ran)
  README.md
```

---

## Setup

**Python version:** 3.11.15 (use the existing venv)

```bash
# Activate the venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows

# Install dependencies
pip install librosa soundfile torch torchvision \
            scikit-learn matplotlib seaborn ipywidgets sounddevice
```

> **Mac M-series users:** PyTorch will automatically use the MPS GPU. No extra setup needed.

---

## Running the Notebook

Open `animal_sound_cnn.py` and copy each `# ║ CELL N` block into a separate Jupyter cell. Run them **in order**.

| Cell | What it does | Run time |
|---|---|---|
| 1 | Imports & config | instant |
| 2 | Leakage-proof train/test split + 3 safety asserts | instant |
| 3 | Dataset class, DataLoaders, spectrogram sanity plot | ~1 min |
| 4 | CNN model definition | instant |
| 5 | Training loop (30 epochs, saves best checkpoint) | ~30–45 min |
| 6 | Training curves plot | instant |
| 7 | Classification report + confusion matrix | ~1 min |
| 8 | `predict_file()` — inference on any audio file | instant |
| 9 | In-notebook recorder (or use QuickTime) | — |
| 10 | Run prediction on your own recording | instant |

---

## Data Leakage Prevention

This was a key issue we solved. Three hard assertions in **Cell 2** enforce:

1. ✅ No augmented clips in the test set
2. ✅ No stem overlap between train and test (same file can't appear twice)
3. ✅ No augmented clip whose source file is in the test set

If any assertion fails the notebook crashes immediately before training — you will see which check failed.

The `split` column in `labels.csv` is **ignored** — the split is rebuilt from scratch in memory every run using only real clip filenames.

---

## Model Architecture

```
Input: (batch, 1, 128, T)   ← mel spectrogram, single channel

ConvBlock × 4:
  Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU → MaxPool2d → Dropout2d
  Channels: 1 → 32 → 64 → 128 → 256

Global Average Pool (mean over H, W)   ← MPS-safe, no AdaptiveAvgPool

Classifier:
  Linear(256, 512) → ReLU → Dropout(0.5) → Linear(512, 6)

Output: (batch, 6) logits
```

**Training config:**
- Loss: CrossEntropyLoss with label smoothing 0.1
- Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)
- Scheduler: CosineAnnealingLR
- SpecAugment on training data (time + frequency masking)

---

## Results

| Metric | Value |
|---|---|
| Test accuracy | ~98% |
| Test set size | 398 real clips |

```
              precision    recall  f1-score   support
        bird       1.00      0.98      0.99        64
         cat       0.93      0.90      0.91        48
         cow       0.96      0.96      0.96        23
         dog       0.94      0.98      0.96        48
        frog       0.94      1.00      0.97        15
    accuracy                           0.98       398
```

> **Note:** cow (n=23) and frog (n=15) have small test sets due to limited real source data. Per-class metrics for these have higher variance.

---

## Testing with Your Own Sound

**Option A — QuickTime (easiest, no install needed):**
1. Open QuickTime → File → New Audio Recording
2. Record your animal sound → Save as `.m4a`
3. In Cell 10: `predict_file("/path/to/recording.m4a")`

**Option B — Record directly in the notebook (Cell 9):**
```python
import sounddevice as sd
import soundfile as sf

RECORD_SECONDS = 4
audio = sd.rec(int(RECORD_SECONDS * 22050), samplerate=22050,
               channels=1, dtype="float32")
sd.wait()
sf.write("my_recording.wav", audio, 22050)
predict_file("my_recording.wav")
```

`predict_file()` outputs a 3-panel plot: waveform, mel spectrogram, and confidence bar chart for all 6 classes.

---

## Data Sources

| Dataset | License | Link |
|---|---|---|
| YashNita/Animal-Sound-Dataset | Public | [GitHub](https://github.com/YashNita/Animal-Sound-Dataset) |
| ESC-50 | CC BY-NC | [GitHub](https://github.com/karolpiczak/ESC-50) |
| earthspecies macaques | CC0 | [Internet Archive](https://archive.org/details/macaque_coo_calls) |
| AI hub | ? | [AI hub] https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=644 |
---

## Common Issues

**`RuntimeError: Adaptive pool MPS`** — make sure you are using the fixed Cell 4 with `x.mean(dim=[2,3])` instead of `AdaptiveAvgPool2d`.

**`SystemExit: 2` when running as script** — add `sys.argv = ['']` at the top or run as notebook cells, not as a standalone script.

**`Illegal Audio-MPEG-Header` warnings** — harmless, librosa auto-recovers from slightly malformed mp3 headers. Training is not affected.

**Augmentation skipped** — run `pip install librosa soundfile` and restart the kernel.


##------------------------------------------------------------------------------------
# Code Execution Order

## Project Structure
dataset/
├── labels.csv
├── audio/          ← origin audio file
└── mel_cache/      ← pre-processed cache (.npy)

## Execution Method

### STEP 1 — Pre-processing in the local environment (only once)
1. `pip install -r requirements.txt`
2. `DATASET_ROOT` Modify the path to your local path
3. Run in the order below
   - Cell 1 (Config)
   - Cell 2b (Leakage Fix)
   - Cell 2c (Leakage Verify) → ✅ Check the NO LEAKAGE
   - Cell 5 (Random Forest Check) → ✅ Check the Looks clean
   - Cell "Making cache" → be created mel_cache folder (about 10~20m)
4. `mel_cache` Compressing a folder to zip

### STEP 2 — Google Drive Upload
Upload to Drive in the structure below:
📁 MyDrive/Annimal_CNN/dataset/
     ├── labels.csv
     └── mel_cache.zip

### STEP 3 — Learn in the Colab
1. Choose the **T4 GPU** for Runtime type
2. Run in the order below (Cell 2c, Cell 5 are skipped):
   - Cell 1 (Config + Drive mount)
   - Cell 2 (Dataset cache version)
   - Cell 2b (Leakage Fix)
   - Cell 3 (DataLoader)
   - Cell 4 (Model)
   - Cell 8 (Training) 🚀
   - Cell 9 (Training Curves)
   - Cell 10 (Evaluation)

## Precautions
- Skip Cell 2c and Cell 5 on Colab, as they require the audio folder.
- If the Colab session disconnects, you need to unzip mel_cache again (Cell 1 handles this automatically).
- Keep num_workers=0 fixed (for Windows Jupyter compatibility).

## learning time prediction
| environment | per epoch | 30 epoch |
|------|---------|----------|
| local CPU | ~9m | ~5h |
| Colab T4 GPU | ~30s | ~15m |

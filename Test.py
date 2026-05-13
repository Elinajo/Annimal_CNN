#%%
"""
Animal Sound Dataset Compiler — 6 Classes × 1000 Clips
========================================================
Builds a balanced 6-class animal sound dataset by pulling from multiple
free sources and filling gaps with audio augmentation.

CLASSES (6):  cat | dog | bird | cow | frog | macaque

SOURCES (in priority order):
  1. YashNita/Animal-Sound-Dataset   (GitHub, auto-download)
     -> cat:200, dog:200, bird:200, cow:75, frog:35
  2. ESC-50 (karolpiczak)            (GitHub, auto-download)
     -> cat:40, dog:40, cow:40, frog:40, hen/rooster->bird:80
  3. Xeno-Canto API v2               (no key needed, bird + frog species)
     -> bird: hundreds per species
     -> frog: Lithobates, Rana, Hyla, Bufo species
  4. earthspecies macaques           (Internet Archive, CC0, ~126 MB)
     -> macaque: 7285 clips capped at 1000
  5. Augmentation (librosa)          (fills any class still under 1000)
     -> pitch shift +/-2 semitones, time stretch x0.85/x1.15, add noise

OUTPUT:
  dataset/
    audio/<label>/*.wav
    labels.csv   (filename, label, source, split)

USAGE:
  pip install requests tqdm librosa soundfile numpy
  python compile_dataset.py

  Flags:
    --output-dir   Output folder           (default: ./dataset)
    --target       Clips per class          (default: 1000)
    --test-ratio   Fraction for test set    (default: 0.2)
    --seed         Random seed              (default: 42)
    --skip-xc      Skip Xeno-Canto API
    --skip-aug     Skip augmentation step
"""

import argparse
import csv
import io
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────

YASHNITA_ZIP_URL = "https://github.com/YashNita/Animal-Sound-Dataset/archive/refs/heads/master.zip"
ESC50_ZIP_URL    = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
MACAQUE_ZIP_URL  = "https://archive.org/download/macaque_coo_calls/macaques.zip"

HEADERS = {"User-Agent": "AnimalSoundDatasetCompiler/3.0 (academic project)"}

# YashNita Turkish folder -> English label
YASHNITA_MAP = {
    "Kedi-Part1":  "cat",   "Kedi-Part2":  "cat",
    "Kopek-Part1": "dog",   "Kopek-Part2": "dog",
    "Kus-Part1":   "bird",  "Kus-Part2":   "bird",
    "Inek":    "cow",
    "Kurbaga": "frog",
}

# ESC-50 category -> our label (only the ones we want)
ESC50_MAP = {
    "cat":            "cat",
    "dog":            "dog",
    "cow":            "cow",
    "frog":           "frog",
    "chirping_birds": "bird",
    "hen":            "bird",
    "rooster":        "bird",
}

# Xeno-Canto species per class
XC_SPECIES = {
    "bird": [
        "Turdus merula",
        "Parus major",
        "Erithacus rubecula",
        "Cyanocitta cristata",
        "Hirundo rustica",
        "Corvus cornix",
    ],
    "frog": [
        "Lithobates catesbeianus",
        "Hyla arborea",
        "Rana temporaria",
        "Eleutherodactylus coqui",
        "Bufo bufo",
    ],
}

TARGET_CLASSES = {"cat", "dog", "bird", "cow", "frog", "macaque"}


# ── HELPERS ───────────────────────────────────────────────────────────────────

def download_zip(url: str, dest: Path, label: str) -> bool:
    try:
        r = requests.get(url, stream=True, headers=HEADERS, timeout=60)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"  {label}"
        ) as bar:
            for chunk in r.iter_content(8192):
                f.write(chunk)
                bar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False


def count_label(rows, label):
    return sum(1 for r in rows if r[1] == label)


def still_needed(rows, label, target):
    return max(0, target - count_label(rows, label))


def print_counts(rows, stage=""):
    from collections import Counter
    c = Counter(r[1] for r in rows)
    parts = "  ".join(f"{k}:{v}" for k, v in sorted(c.items()))
    print(f"  [{stage}]  {parts}")


# ── SOURCE 1: YashNita ────────────────────────────────────────────────────────

def pull_yashnita(out: Path, rows: list, target: int, seed: int):
    print("\n=== [1/5] YashNita/Animal-Sound-Dataset ===")
    tmp = out / "_ys.zip"
    if not download_zip(YASHNITA_ZIP_URL, tmp, "YashNita"):
        return

    rng = random.Random(seed)
    with zipfile.ZipFile(tmp) as zf:
        by_label = {}
        for entry in zf.namelist():
            parts = entry.split("/")
            if len(parts) < 3 or not parts[-1].lower().endswith(".wav"):
                continue
            label = YASHNITA_MAP.get(parts[1])
            if label in TARGET_CLASSES:
                by_label.setdefault(label, []).append(entry)

        for label, files in by_label.items():
            rng.shuffle(files)
            dest_dir = out / "audio" / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            for entry in tqdm(files[:target], desc=f"  {label}"):
                fname = Path(entry).name
                dest = dest_dir / fname
                if not dest.exists():
                    dest.write_bytes(zf.read(entry))
                rows.append((str(dest.relative_to(out)), label, "YashNita"))

    tmp.unlink(missing_ok=True)
    print_counts(rows, "after YashNita")


# ── SOURCE 2: ESC-50 ─────────────────────────────────────────────────────────

def pull_esc50(out: Path, rows: list, target: int, seed: int):
    print("\n=== [2/5] ESC-50 (karolpiczak/ESC-50) ===")
    tmp = out / "_esc50.zip"
    if not download_zip(ESC50_ZIP_URL, tmp, "ESC-50 (~170 MB)"):
        return

    rng = random.Random(seed + 1)
    with zipfile.ZipFile(tmp) as zf:
        meta_entry = next(n for n in zf.namelist() if n.endswith("esc50.csv"))
        with zf.open(meta_entry) as mf:
            meta = list(csv.DictReader(io.TextIOWrapper(mf)))

        by_label = {}
        for row in meta:
            label = ESC50_MAP.get(row["category"])
            if label in TARGET_CLASSES:
                audio_key = f"ESC-50-master/audio/{row['filename']}"
                if audio_key in zf.namelist():
                    by_label.setdefault(label, []).append((audio_key, row["filename"]))

        for label, files in by_label.items():
            need = still_needed(rows, label, target)
            if need <= 0:
                print(f"  {label}: already full, skipping")
                continue
            rng.shuffle(files)
            dest_dir = out / "audio" / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            added = 0
            for audio_key, fname in tqdm(files, desc=f"  {label} (ESC-50)"):
                if added >= need:
                    break
                dest = dest_dir / f"esc_{fname}"
                if not dest.exists():
                    dest.write_bytes(zf.read(audio_key))
                rows.append((str(dest.relative_to(out)), label, "ESC-50"))
                added += 1

    tmp.unlink(missing_ok=True)
    print_counts(rows, "after ESC-50")


# ── SOURCE 3: Xeno-Canto ─────────────────────────────────────────────────────

def xc_search_all(species: str) -> list:
    # Xeno-Canto updated to API v3 in 2024
    query = f"{species} type:song"
    url = f"https://xeno-canto.org/api/2/recordings?query={requests.utils.quote(query)}"
    
    # Try v3 first, fall back to direct search endpoint
    v3_url = f"https://api.xeno-canto.org/2/recordings?query={requests.utils.quote(query)}"
    
    for attempt_url in [url, v3_url]:
        try:
            r = requests.get(attempt_url, headers=HEADERS, timeout=20)
            if r.ok:
                data = r.json()
                recs = data.get("recordings", [])
                pages = int(data.get("numPages", 1))
                for p in range(2, min(pages + 1, 5)):
                    r2 = requests.get(attempt_url + f"&page={p}", headers=HEADERS, timeout=20)
                    if r2.ok:
                        recs.extend(r2.json().get("recordings", []))
                    time.sleep(0.4)
                return recs
        except Exception as e:
            continue
    
    print(f"    [WARN] XC failed for '{species}'")
    return []


def pull_xencanto(out: Path, rows: list, target: int, seed: int):
    """Replaced XC (now requires API key) with Freesound tag-search previews."""
    print("\n=== [3/5] Freesound tag-search (replaces Xeno-Canto) ===")
    rng = random.Random(seed + 2)

    # Freesound search API - token auth only needed for full download,
    # previews (128kbps mp3) are public. Get a free token at freesound.org/apiv2/apply
    # For now we use a public client_id for search metadata only:
    FREESOUND_TOKEN = "YOUR_FREESOUND_TOKEN"  # <-- paste your token here
    
    FREESOUND_TAGS = {
        "bird": ["bird", "birdsong", "bird-call", "birds"],
        "frog": ["frog", "frog-call", "frogs", "toad"],
        "cat":  ["cat", "meow", "cat-meow"],
        "dog":  ["dog", "bark", "dog-bark"],
        "cow":  ["cow", "moo", "cattle"],
    }

    for label, tags in FREESOUND_TAGS.items():
        need = still_needed(rows, label, target)
        if need <= 0:
            print(f"  {label}: already full, skipping")
            continue

        dest_dir = out / "audio" / label
        dest_dir.mkdir(parents=True, exist_ok=True)

        all_results = []
        for tag in tags:
            url = (f"https://freesound.org/apiv2/search/text/"
                   f"?query={tag}&filter=tag:{tag}&fields=id,name,previews"
                   f"&token={FREESOUND_TOKEN}&page_size=150")
            try:
                r = requests.get(url, headers=HEADERS, timeout=20)
                if r.ok:
                    all_results.extend(r.json().get("results", []))
                time.sleep(1.1)  # Freesound rate limit: 1 req/sec
            except Exception as e:
                print(f"  [WARN] Freesound {tag}: {e}")

        rng.shuffle(all_results)
        downloaded = 0
        for rec in tqdm(all_results, desc=f"  {label} (Freesound)"):
            if downloaded >= need:
                break
            preview_url = rec.get("previews", {}).get("preview-hq-mp3", "")
            if not preview_url:
                continue
            fname = f"fs_{rec['id']}.mp3"
            dest = dest_dir / fname
            if not dest.exists():
                try:
                    r = requests.get(preview_url, headers=HEADERS, timeout=20)
                    r.raise_for_status()
                    dest.write_bytes(r.content)
                    time.sleep(0.5)
                except Exception:
                    continue
            rows.append((str(dest.relative_to(out)), label, "Freesound"))
            downloaded += 1

    print_counts(rows, "after Freesound")


# ── SOURCE 4: Macaques ───────────────────────────────────────────────────────

def pull_macaques(out: Path, rows: list, target: int, seed: int):
    print("\n=== [4/5] earthspecies macaques (Internet Archive, CC0) ===")
    need = still_needed(rows, "macaque", target)
    if need <= 0:
        print("  macaque: already full")
        return

    tmp = out / "_macaques.zip"
    if not download_zip(MACAQUE_ZIP_URL, tmp, "macaques.zip (~126 MB)"):
        return

    rng = random.Random(seed + 3)
    dest_dir = out / "audio" / "macaque"
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(tmp) as zf:
        wav_entries = [e for e in zf.namelist() if e.lower().endswith(".wav")]
        rng.shuffle(wav_entries)
        for entry in tqdm(wav_entries[:need], desc="  macaque"):
            fname = Path(entry).name
            dest = dest_dir / fname
            if not dest.exists():
                dest.write_bytes(zf.read(entry))
            rows.append((str(dest.relative_to(out)), "macaque", "earthspecies"))

    tmp.unlink(missing_ok=True)
    print_counts(rows, "after macaques")


# ── SOURCE 5: Augmentation ───────────────────────────────────────────────────

def augment_to_target(out: Path, rows: list, target: int, seed: int):
    try:
        import librosa
        import soundfile as sf
    except ImportError:
        print("\n  [SKIP] librosa/soundfile not installed — skipping augmentation")
        print("  pip install librosa soundfile")
        return

    print("\n=== [5/5] Augmentation (librosa) — filling gaps to target ===")
    rng = random.Random(seed + 4)
    np.random.seed(seed + 5)

    AUG_OPS = [
        ("pitch_up",     lambda y, sr: librosa.effects.pitch_shift(y, sr=sr, n_steps=2)),
        ("pitch_dn",     lambda y, sr: librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)),
        ("stretch_fast", lambda y, sr: librosa.effects.time_stretch(y, rate=1.15)),
        ("stretch_slow", lambda y, sr: librosa.effects.time_stretch(y, rate=0.85)),
        ("noise",        lambda y, sr: (y + 0.005 * np.random.randn(len(y))).astype(y.dtype)),
    ]

    for label in sorted(TARGET_CLASSES):
        need = still_needed(rows, label, target)
        if need <= 0:
            continue

        existing = [r[0] for r in rows if r[1] == label and r[2] != "augmented"]
        if not existing:
            print(f"  [WARN] No source files for '{label}', cannot augment")
            continue

        print(f"  {label}: generating {need} augmented clips ...")
        dest_dir = out / "audio" / label
        aug_count = 0

        with tqdm(total=need, desc=f"  {label} (aug)") as bar:
            while aug_count < need:
                src_rel = rng.choice(existing)
                src = out / src_rel
                if not src.exists():
                    continue
                op_name, op_fn = rng.choice(AUG_OPS)
                try:
                    y, sr = librosa.load(str(src), sr=None, mono=True)
                    if len(y) == 0:
                        continue
                    y_aug = op_fn(y, sr)
                    peak = np.abs(y_aug).max()
                    if peak > 0:
                        y_aug = y_aug / peak * 0.95
                    fname = f"aug_{aug_count:05d}_{op_name}_{src.stem[:30]}.wav"
                    dest = dest_dir / fname
                    sf.write(str(dest), y_aug, sr)
                    rows.append((str(dest.relative_to(out)), label, "augmented"))
                    aug_count += 1
                    bar.update(1)
                except Exception:
                    continue

    print_counts(rows, "after augmentation")


# ── CSV + SUMMARY ─────────────────────────────────────────────────────────────

def write_csv(out: Path, rows: list, test_ratio: float, seed: int) -> list:
    by_label = {}
    for row in rows:
        by_label.setdefault(row[1], []).append(row)

    rng = random.Random(seed + 99)
    final = []
    for label, items in sorted(by_label.items()):
        shuffled = items[:]
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * test_ratio))
        for r in shuffled[cut:]:
            final.append((*r, "train"))
        for r in shuffled[:cut]:
            final.append((*r, "test"))

    csv_path = out / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "source", "split"])
        w.writerows(final)

    print(f"\n  labels.csv saved -> {csv_path}  ({len(final)} rows)")
    return final


def print_summary(rows: list):
    from collections import Counter
    labels  = Counter(r[1] for r in rows)
    sources = Counter(r[2] for r in rows)
    splits  = Counter(r[3] for r in rows)

    print("\n" + "=" * 60)
    print(f"  TOTAL CLIPS  : {len(rows)}")
    print(f"  CLASSES      : {len(labels)}")
    print(f"  By source    : {dict(sources)}")
    print(f"  By split     : {dict(splits)}")
    print("\n  Class distribution:")
    for label, n in sorted(labels.items(), key=lambda x: -x[1]):
        bar = "█" * (n // 20)
        print(f"    {label:<12} {n:>5}  {bar}")
    print("=" * 60)
    print("""
  Next steps:
    pip install librosa soundfile torch torchvision
    Load labels.csv -> compute mel spectrograms -> train CNN
""")



# %%
# ── Run this instead of the argparse main() when inside Jupyter ──

import sys
sys.argv = ['']   # clear Jupyter's args so argparse doesn't choke

# OR just call the functions directly:

out = Path("./dataset")
out.mkdir(parents=True, exist_ok=True)
(out / "audio").mkdir(exist_ok=True)

TARGET   = 1000
SEED     = 42
TEST_RATIO = 0.2
SKIP_XC  = False
SKIP_AUG = False

rows = []

pull_yashnita(out,  rows, TARGET, SEED)
pull_esc50(out,     rows, TARGET, SEED)
if not SKIP_XC:
    pull_xencanto(out, rows, TARGET, SEED)
pull_macaques(out,  rows, TARGET, SEED)
if not SKIP_AUG:
    augment_to_target(out, rows, TARGET, SEED)

final = write_csv(out, rows, TEST_RATIO, SEED)
print_summary(final)
# %%
"augmentation"
# Re-run augmentation only on the existing dataset
import librosa  # now installed
import soundfile as sf

out = Path("./dataset")

# Reload existing rows from labels.csv
rows = []
with open(out / "labels.csv") as f:
    for row in csv.DictReader(f):
        rows.append((row["filename"], row["label"], row["source"]))

# Now augment to 1000
augment_to_target(out, rows, TARGET=1000, seed=42)

# Rewrite CSV
final = write_csv(out, rows, test_ratio=0.2, seed=42)
print_summary(final)
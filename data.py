#%%

"""
Animal Sound Dataset Compiler
==============================
Pulls animal audio clips from multiple free, open-license sources and
compiles them into a single unified dataset with a master CSV.

Sources:
  1. ESC-50       — 2000 clips / 50 classes, 10 are animal classes (~400 clips)
  2. FSD50K       — 51k clips / 200 classes; animal subset filtered by label
  3. Xeno-Canto   — Bird sounds via public API v2 (no key needed)

Output layout:
  dataset/
    audio/
      <label>/
        <filename>.wav
    labels.csv          ← filename, label, source, split columns

Usage:
  pip install requests tqdm soundfile numpy pandas
  python animal_sound_dataset_compiler.py

  # Flags
  --output-dir   Path for the dataset folder           (default: ./dataset)
  --xc-species   Comma-separated Xeno-Canto species    (default: preset list)
  --xc-max       Max clips per XC species              (default: 100)
  --fsd50k-path  If you already downloaded FSD50K zip, point here
  --esc50-path   If you already downloaded ESC-50 zip, point here
  --skip-xc      Skip Xeno-Canto download
  --skip-fsd     Skip FSD50K download
  --skip-esc     Skip ESC-50 download
"""

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"

# ESC-50 categories that are animals
ESC50_ANIMAL_LABELS = {
    "dog", "rooster", "pig", "cow", "frog", "cat",
    "hen", "insects", "sheep", "crow",
}

# FSD50K labels that map to animals (subset — expand as needed)
FSD50K_ANIMAL_LABELS = {
    "Dog", "Cat", "Frog", "Bird", "Crow", "Rooster", "Pig", "Cow",
    "Sheep", "Insect", "Cricket", "Mosquito", "Bee, wasp, etc.",
    "Animal", "Wild animals", "Horse", "Elephant", "Duck", "Goose",
    "Owl", "Canidae, dogs, wolves", "Domestic animals, pets",
}

# Xeno-Canto default species to pull (bird names / scientific names)
DEFAULT_XC_SPECIES = [
    "Turdus merula",          # Common Blackbird
    "Parus major",            # Great Tit
    "Erithacus rubecula",     # European Robin
    "Corvus cornix",          # Hooded Crow
    "Cyanocitta cristata",    # Blue Jay
    "Bubo bubo",              # Eagle Owl
    "Cuculus canorus",        # Common Cuckoo
    "Streptopelia decaocto",  # Collared Dove
    "Pica pica",              # Eurasian Magpie
    "Hirundo rustica",        # Barn Swallow
]

HEADERS = {"User-Agent": "AnimalSoundDatasetCompiler/1.0 (academic project)"}

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    """Convert label to safe directory name."""
    return re.sub(r"[^\w]+", "_", text.lower()).strip("_")


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Stream-download a file with a progress bar. Returns True on success."""
    try:
        r = requests.get(url, stream=True, headers=HEADERS, timeout=30)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc or dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  [WARN] Could not download {url}: {e}")
        return False


def write_wav_bytes(data: bytes, dest: Path):
    dest.write_bytes(data)


# ---------------------------------------------------------------------------
# SOURCE 1 — ESC-50
# ---------------------------------------------------------------------------

def compile_esc50(output_dir: Path, zip_path: Path | None, rows: list):
    print("\n=== ESC-50 ===")
    tmp_zip = output_dir / "_esc50.zip"

    if zip_path and zip_path.exists():
        tmp_zip = zip_path
        print(f"  Using local zip: {zip_path}")
    else:
        print("  Downloading ESC-50 (~600 MB)…")
        if not download_file(ESC50_ZIP_URL, tmp_zip, "ESC-50"):
            print("  Skipping ESC-50.")
            return

    print("  Extracting animal clips…")
    with zipfile.ZipFile(tmp_zip) as zf:
        meta_name = next(n for n in zf.namelist() if n.endswith("esc50.csv"))
        with zf.open(meta_name) as mf:
            reader = csv.DictReader(io.TextIOWrapper(mf))
            meta = list(reader)

        for row in tqdm(meta, desc="ESC-50 clips"):
            label = row["category"]
            if label not in ESC50_ANIMAL_LABELS:
                continue
            audio_name = f"ESC-50-master/audio/{row['filename']}"
            if audio_name not in zf.namelist():
                continue
            label_slug = slugify(label)
            dest_dir = output_dir / "audio" / label_slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / row["filename"]
            if not dest.exists():
                dest.write_bytes(zf.read(audio_name))
            rows.append({
                "filename": str(dest.relative_to(output_dir)),
                "label": label,
                "source": "ESC-50",
                "split": "train" if row.get("fold", "1") != "5" else "test",
            })

    if zip_path is None:
        tmp_zip.unlink(missing_ok=True)
    print(f"  Done. ESC-50 animal clips added: {sum(1 for r in rows if r['source']=='ESC-50')}")


# ---------------------------------------------------------------------------
# SOURCE 2 — FSD50K  (requires manual download — too large to auto-fetch)
# ---------------------------------------------------------------------------
#
# FSD50K on Zenodo ships as MULTIPLE files (not a single zip):
#   FSD50K.dev_audio.zip   (parts .z01/.z02/... + .zip)  ← audio
#   FSD50K.eval_audio.zip
#   FSD50K.ground_truth.zip                               ← CSVs
#   FSD50K.metadata.zip
#
# Easiest approach: extract everything into one folder and pass that folder
# with --fsd50k-path /path/to/FSD50K_extracted/
#
# Alternatively pass any ONE of the zip files and the function will look for
# sibling files automatically.
# ---------------------------------------------------------------------------

import tarfile

def _iter_fsd50k_csv(fsd_root: Path):
    """Find and yield (split, list-of-dicts) from ground_truth CSVs."""
    gt_dir = fsd_root / "FSD50K.ground_truth"
    if not gt_dir.exists():
        # try flat layout
        gt_dir = fsd_root
    for csv_file in gt_dir.glob("*.csv"):
        name = csv_file.stem.lower()
        if "dev" in name:
            split = "train"
        elif "eval" in name:
            split = "test"
        else:
            continue
        with open(csv_file, newline="") as f:
            yield split, list(csv.DictReader(f))


def compile_fsd50k(output_dir: Path, fsd_path: Path | None, rows: list):
    print("\n=== FSD50K ===")
    if not fsd_path or not fsd_path.exists():
        print("  FSD50K not provided.")
        print("  Download from: https://zenodo.org/record/4060432")
        print("  Extract all zips into one folder, then re-run with:")
        print("  --fsd50k-path /path/to/FSD50K_extracted/")
        print("  Skipping FSD50K.\n")
        return

    # Accept either a directory (extracted) or a single zip file
    if fsd_path.is_dir():
        fsd_root = fsd_path
    elif fsd_path.suffix in (".zip", ".gz", ".tar"):
        # Try to extract into a temp subfolder next to the archive
        fsd_root = fsd_path.parent / "FSD50K_extracted"
        if not fsd_root.exists():
            fsd_root.mkdir()
            print(f"  Extracting {fsd_path.name} → {fsd_root} …")
            if fsd_path.suffix == ".zip" or fsd_path.name.endswith(".zip"):
                with zipfile.ZipFile(fsd_path) as zf:
                    zf.extractall(fsd_root)
            elif fsd_path.name.endswith((".tar.gz", ".tgz", ".tar")):
                with tarfile.open(fsd_path) as tf:
                    tf.extractall(fsd_root)
            else:
                print(f"  [ERROR] Unrecognised archive format: {fsd_path.suffix}")
                return
    else:
        print(f"  [ERROR] --fsd50k-path must be a directory or archive. Got: {fsd_path}")
        return

    print(f"  Reading FSD50K from: {fsd_root}")
    before = len(rows)

    # Locate audio directories
    dev_audio_dir  = next((fsd_root / d for d in ["FSD50K.dev_audio",  "dev_audio"]  if (fsd_root / d).exists()), None)
    eval_audio_dir = next((fsd_root / d for d in ["FSD50K.eval_audio", "eval_audio"] if (fsd_root / d).exists()), None)

    split_audio = {}
    if dev_audio_dir:
        split_audio["train"] = dev_audio_dir
    if eval_audio_dir:
        split_audio["test"] = eval_audio_dir

    if not split_audio:
        print("  [ERROR] Could not find dev_audio / eval_audio folders inside FSD50K directory.")
        print(f"  Contents of {fsd_root}: {[p.name for p in fsd_root.iterdir()]}")
        return

    csv_found = list(_iter_fsd50k_csv(fsd_root))
    if not csv_found:
        print(f"  [ERROR] No ground_truth CSVs found under {fsd_root}")
        return

    for split, meta in csv_found:
        audio_dir = split_audio.get(split)
        if not audio_dir:
            continue
        for row in tqdm(meta, desc=f"FSD50K {split}"):
            labels_raw = row.get("labels", "")
            matched = [l for l in labels_raw.split(",") if l.strip() in FSD50K_ANIMAL_LABELS]
            if not matched:
                continue
            primary_label = matched[0].strip()
            fname = str(row.get("fname", "")).strip() + ".wav"
            src = audio_dir / fname
            if not src.exists():
                continue
            label_slug = slugify(primary_label)
            dest_dir = output_dir / "audio" / label_slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / fname
            if not dest.exists():
                shutil.copy2(src, dest)
            rows.append({
                "filename": str(dest.relative_to(output_dir)),
                "label": primary_label,
                "source": "FSD50K",
                "split": split,
            })

    print(f"  Done. FSD50K animal clips added: {len(rows) - before}")


# ---------------------------------------------------------------------------
# SOURCE 3 — Xeno-Canto (bird sounds, public API v2, no key)
# ---------------------------------------------------------------------------

def xc_search(species: str, quality_min: str = "C") -> list:
    """Query Xeno-Canto API v2 for a species, return list of recording dicts."""
    query = f"{species} q>:{quality_min} type:song"
    url = f"https://xeno-canto.org/api/2/recordings?query={requests.utils.quote(query)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
        all_recs = data.get("recordings", [])
        # Paginate if needed
        pages = int(data.get("numPages", 1))
        for p in range(2, min(pages + 1, 4)):   # cap at 3 pages to be polite
            r2 = requests.get(url + f"&page={p}", headers=HEADERS, timeout=20)
            if r2.ok:
                all_recs.extend(r2.json().get("recordings", []))
            time.sleep(0.5)
        return all_recs
    except Exception as e:
        print(f"  [WARN] XC query failed for '{species}': {e}")
        return []


def compile_xc(output_dir: Path, species_list: list, max_per_species: int, rows: list):
    print("\n=== Xeno-Canto ===")
    before = len(rows)
    for species in species_list:
        label_slug = slugify(species.split()[-1])   # use genus epithet as label
        dest_dir = output_dir / "audio" / label_slug
        dest_dir.mkdir(parents=True, exist_ok=True)

        print(f"  Searching XC for '{species}'…")
        recs = xc_search(species)
        random.shuffle(recs)
        recs = recs[:max_per_species]

        for rec in tqdm(recs, desc=f"  {species}"):
            file_url = rec.get("file", "")
            if not file_url.startswith("http"):
                file_url = "https:" + file_url
            xc_id = rec.get("id", "unknown")
            ext = rec.get("file-name", "audio.mp3").rsplit(".", 1)[-1]
            fname = f"xc_{xc_id}.{ext}"
            dest = dest_dir / fname
            if dest.exists():
                pass  # already downloaded
            else:
                try:
                    r = requests.get(file_url, headers=HEADERS, timeout=30)
                    r.raise_for_status()
                    dest.write_bytes(r.content)
                    time.sleep(0.3)  # be polite to XC servers
                except Exception as e:
                    print(f"    [WARN] Skip {xc_id}: {e}")
                    continue
            rows.append({
                "filename": str(dest.relative_to(output_dir)),
                "label": species,
                "source": "Xeno-Canto",
                "split": "train",
            })

    print(f"  Done. Xeno-Canto clips added: {len(rows) - before}")


# ---------------------------------------------------------------------------
# FINALIZE — write CSV + summary
# ---------------------------------------------------------------------------

def write_csv(output_dir: Path, rows: list):
    csv_path = output_dir / "labels.csv"
    fieldnames = ["filename", "label", "source", "split"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nLabels CSV written → {csv_path}")


def print_summary(rows: list):
    from collections import Counter
    labels = Counter(r["label"] for r in rows)
    sources = Counter(r["source"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    print("\n" + "="*50)
    print(f"TOTAL CLIPS : {len(rows)}")
    print(f"CLASSES     : {len(labels)}")
    print(f"\nBy source   : {dict(sources)}")
    print(f"By split    : {dict(splits)}")
    print("\nClass distribution (top 20):")
    for label, count in labels.most_common(20):
        bar = "█" * (count // 5)
        print(f"  {label:<30} {count:>5}  {bar}")
    print("="*50)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Animal Sound Dataset Compiler")
    parser.add_argument("--output-dir", default="./dataset", help="Output directory")
    parser.add_argument("--xc-species", default=None, help="Comma-separated XC species")
    parser.add_argument("--xc-max", type=int, default=100, help="Max XC clips per species")
    parser.add_argument("--fsd50k-path", default=None, help="Path to local FSD50K zip")
    parser.add_argument("--esc50-path", default=None, help="Path to local ESC-50 zip")
    parser.add_argument("--skip-xc", action="store_true")
    parser.add_argument("--skip-fsd", action="store_true")
    parser.add_argument("--skip-esc", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audio").mkdir(exist_ok=True)

    rows = []

    if not args.skip_esc:
        compile_esc50(output_dir, Path(args.esc50_path) if args.esc50_path else None, rows)

    if not args.skip_fsd:
        compile_fsd50k(output_dir, Path(args.fsd50k_path) if args.fsd50k_path else None, rows)

    if not args.skip_xc:
        species = (
            [s.strip() for s in args.xc_species.split(",")]
            if args.xc_species
            else DEFAULT_XC_SPECIES
        )
        compile_xc(output_dir, species, args.xc_max, rows)

    write_csv(output_dir, rows)
    print_summary(rows)

    print("\nNext steps:")
    print("  1. pip install librosa soundfile  — for audio loading in your CNN pipeline")
    print("  2. Convert .mp3 clips if needed:  ffmpeg -i input.mp3 output.wav")
    print("  3. Load labels.csv → train/test split → mel spectrogram → CNN input")


if __name__ == "__main__":
    main()

# %%

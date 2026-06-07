import os
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

# ==========================================
# Settings
# ==========================================
INPUT_DIR = Path(r"D:\admin\Desktop\cd\Annimal_CNN\dataset\raw_new_audio\bird_raw") 
OUTPUT_DIR = Path(r"D:\admin\Desktop\cd\Annimal_CNN\dataset\chunked_audio\bird")

TRIM_SECONDS = 7.0   
CHUNK_SECONDS = 4.0  
TARGET_SR = 22050 
# ==========================================

def process_and_chunk_audio():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_extensions = ['.mp3', '.wav', '.m4a']
    
    all_files = [f for f in INPUT_DIR.rglob("*") if f.suffix.lower() in audio_extensions]
    
    if not all_files:
        print(f"\n[Info] No audio files found in '{INPUT_DIR}'.")
        print("Please check if the files are correctly placed in the folder!")
        return
    
    print(f"\n[Start] Processing {len(all_files)} original audio files...")
    print(f"[Settings] Trimming first {TRIM_SECONDS}s, then chunking into {CHUNK_SECONDS}s segments.\n")
    
    total_created = 0
    fail_count = 0
    
    for file_path in tqdm(all_files, desc="Chunking Audio"):
        try:
            y, sr = librosa.load(str(file_path), sr=TARGET_SR, mono=True, offset=TRIM_SECONDS)
            
            chunk_length_samples = int(CHUNK_SECONDS * TARGET_SR)
            total_samples = len(y)
            
            num_chunks = total_samples // chunk_length_samples
            
            if num_chunks == 0:
                continue
                
            for i in range(num_chunks):
                start_sample = i * chunk_length_samples
                end_sample = start_sample + chunk_length_samples
                
                y_chunk = y[start_sample:end_sample]
                
                out_filename = f"{file_path.stem}_{i+1:02d}.wav"
                out_filepath = OUTPUT_DIR / out_filename
                
                sf.write(str(out_filepath), y_chunk, TARGET_SR)
                total_created += 1
                
        except Exception as e:
            print(f"\n[Error] Failed to process {file_path.name}: {e}")
            fail_count += 1
            
    print("\n" + "="*45)
    print("[Done] Audio chunking preprocessing completed!")
    print(f"> Original files: {len(all_files)}")
    print(f"> Created {CHUNK_SECONDS}s training data: {total_created}")
    print(f"> Failed files: {fail_count}")
    print(f"> Saved at: {OUTPUT_DIR.absolute()}")
    print("="*45)

if __name__ == "__main__":
    process_and_chunk_audio()



#%% registering in labels.csv
import pandas as pd
from pathlib import Path

# 경로 설정
CSV_PATH = Path(r"d:\admin\Desktop\cd\Annimal_CNN\dataset\labels.csv")
AUDIO_DIR = Path(r"D:\admin\Desktop\cd\Annimal_CNN\dataset\chunked_audio\bird")

# 1. 기존 CSV 읽기
if CSV_PATH.exists():
    df = pd.read_csv(CSV_PATH)
    existing_files = set(df['filename'])
    new_data = []

    # 2. audio 폴더 스캔해서 새로운 파일만 찾기
    for wav_path in AUDIO_DIR.rglob("*.wav"):
        label = wav_path.parent.name
        relative_path = f"audio/{label}/{wav_path.name}"
        
        if relative_path not in existing_files:
            new_data.append({
                'filename': relative_path,
                'label': label,
                'source': 'user_added',
                'split': 'train'
            })

    # 3. 기존 CSV에 추가하고 저장
    if new_data:
        new_df = pd.DataFrame(new_data)
        updated_df = pd.concat([df, new_df], ignore_index=True)
        updated_df.to_csv(CSV_PATH, index=False)
        print(f"{len(new_data)} new data has been successfully added to labels.csv")
    else:
        print("All files are already registered in labels.csv.")
else:
    print("The labels.csv file could not be found. Please check the path.")
# %%

# %%
import pandas as pd
df = pd.read_csv(r"d:\admin\Desktop\cd\Annimal_CNN\dataset\labels.csv")
print(df['label'].value_counts())
# %%

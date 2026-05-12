import librosa
import numpy as np
import asyncio
import os
import joblib

# 1. Tentukan lokasi file model ML
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "drum_classifier.joblib")

# 2. Load model ke dalam memori server
try:
    classifier_model = joblib.load(MODEL_PATH)
    print("🧠 Model ML (Sang Detektif) berhasil dimuat!")
except Exception as e:
    print(f"⚠️ Peringatan: Model ML tidak ditemukan di {MODEL_PATH}.")
    classifier_model = None

def _analyze_audio_sync(file_path: str):
    try:
        print(f"🎵 Membaca file audio...")
        # Load audio asli
        y, sr = librosa.load(file_path, sr=22050)
        
        print(f"✂️ Mengekstrak suara perkusi/drum menggunakan algoritma HPSS...")
        # --- KEAJAIBAN MATEMATIKA DI SINI ---
        # Librosa memisahkan suara melodi (harmonic) dan pukulan (percussive)
        # Margin 1.0 dan 5.0 membantu agar isolasi drumnya lebih galak/tajam
        y_harmonic, y_percussive = librosa.effects.hpss(y, margin=(1.0, 5.0))
        
        print(f"🥁 Suara drum berhasil diisolasi! Mulai menganalisis ketukan...")
        
        # Kita SEKARANG hanya menggunakan y_percussive (suara drum murni) untuk mencari ketukan
        onset_env = librosa.onset.onset_strength(y=y_percussive, sr=sr)
        
        tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units='time', backtrack=True)
        
        bpm_value = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        
        notes_data = []
        print("🔍 Mengekstrak DNA suara dan menebak instrumen...")
        
        for onset_time in onsets:
            sample_index = int(onset_time * sr)
            slice_end = sample_index + int(0.1 * sr)
            # Ambil potongan audionya juga dari gelombang perkusi yang sudah bersih
            audio_slice = y_percussive[sample_index:slice_end]
            
            if len(audio_slice) > 0:
                mfcc = librosa.feature.mfcc(y=audio_slice, sr=sr, n_mfcc=13)
                mfcc_mean = np.mean(mfcc.T, axis=0).tolist()
                
                instrument_guess = "Unknown"
                if classifier_model:
                    prediction = classifier_model.predict([mfcc_mean])
                    instrument_guess = prediction[0] 
                
                notes_data.append({
                    "time": round(float(onset_time), 3),
                    "instrument": instrument_guess,
                    "mfcc_features": [round(val, 3) for val in mfcc_mean]
                })
        
        print(f"✅ Selesai! Terdeteksi {len(notes_data)} ketukan pada {round(bpm_value)} BPM.")
        
        return {
            "bpm": round(bpm_value),
            "total_notes": len(notes_data),
            "notes": notes_data
        }
        
    except Exception as e:
        print(f"❌ Terjadi kesalahan saat memproses audio: {e}")
        raise e

async def process_audio_file(file_path: str):
    result = await asyncio.to_thread(_analyze_audio_sync, file_path)
    return result
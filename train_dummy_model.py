"""
train_dummy_model.py
--------------------
Script pelatihan model ML menggunakan data sintetik MFCC.

Jalankan script ini SEKALI dari root direktori proyek sebelum menjalankan server:
    python train_dummy_model.py

Script ini akan menghasilkan file: app/models/drum_classifier.joblib
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# 1. KONFIGURASI
# ---------------------------------------------------------------------------
MODEL_OUTPUT_PATH = "app/models/drum_classifier.joblib"
N_MFCC = 13          # Harus sama persis dengan parameter di audio_processing.py
SAMPLES_PER_CLASS = 75
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 2. GENERASI DATA SINTETIK MFCC
# ---------------------------------------------------------------------------
# Setiap instrumen drum memiliki "sidik jari" MFCC yang berbeda.
# Kick drum cenderung memiliki energi rendah pada koefisien awal,
# Snare cenderung memiliki energi yang tersebar lebih merata,
# Hi-Hat cenderung memiliki energi tinggi pada koefisien frekuensi tinggi.

rng = np.random.default_rng(RANDOM_STATE)

def generate_mfcc_samples(base_profile: np.ndarray, n_samples: int, noise_std: float = 1.5) -> np.ndarray:
    """
    Hasilkan beberapa sampel MFCC dengan menambahkan noise Gaussian kecil
    ke sebuah profil dasar, mensimulasikan variasi alami antar pukulan.
    """
    noise = rng.normal(loc=0.0, scale=noise_std, size=(n_samples, N_MFCC))
    return base_profile + noise


# Profil dasar MFCC untuk setiap kelas (nilai rekayasa, mencerminkan karakter frekuensi)
KICK_PROFILE   = np.array([-200,  80, -30,  15, -10,   5,  -3,   2,  -1,  0.5, -0.5,  0.2, -0.1])
SNARE_PROFILE  = np.array([-120,  20,  10, -20,  30, -15,  10,  -5,   8,  -4,    3,  -2,    1])
HIHAT_PROFILE  = np.array([ -80, -10,  30, -35,  25, -30,  20, -25,  18, -20,   15, -15,   10])

kick_samples  = generate_mfcc_samples(KICK_PROFILE,  SAMPLES_PER_CLASS)
snare_samples = generate_mfcc_samples(SNARE_PROFILE, SAMPLES_PER_CLASS)
hihat_samples = generate_mfcc_samples(HIHAT_PROFILE, SAMPLES_PER_CLASS)

# Gabungkan semua data dan buat label
X = np.vstack([kick_samples, snare_samples, hihat_samples])
y = (
    ["Kick"]   * SAMPLES_PER_CLASS +
    ["Snare"]  * SAMPLES_PER_CLASS +
    ["Hi-Hat"] * SAMPLES_PER_CLASS
)

print(f"[INFO] Dataset berhasil dibuat: {X.shape[0]} total sampel, {N_MFCC} fitur per sampel.")
print(f"       Distribusi kelas: Kick={SAMPLES_PER_CLASS}, Snare={SAMPLES_PER_CLASS}, Hi-Hat={SAMPLES_PER_CLASS}")

# ---------------------------------------------------------------------------
# 3. SPLIT DATA: TRAINING & TESTING
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y  # Pastikan setiap kelas terwakili secara proporsional di kedua set
)

print(f"\n[INFO] Split data: {len(X_train)} sampel latih, {len(X_test)} sampel uji.")

# ---------------------------------------------------------------------------
# 4. LATIH MODEL RANDOM FOREST
# ---------------------------------------------------------------------------
print("\n[INFO] Melatih RandomForestClassifier...")

model = RandomForestClassifier(
    n_estimators=100,     # Jumlah pohon keputusan
    max_depth=10,         # Batas kedalaman untuk mencegah overfitting
    random_state=RANDOM_STATE,
    n_jobs=-1             # Gunakan semua core CPU yang tersedia
)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 5. EVALUASI AKURASI
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[HASIL] Akurasi Pelatihan (Training Set) : {model.score(X_train, y_train) * 100:.2f}%")
print(f"[HASIL] Akurasi Pengujian  (Test Set)     : {accuracy * 100:.2f}%")

# ---------------------------------------------------------------------------
# 6. SIMPAN MODEL
# ---------------------------------------------------------------------------
joblib.dump(model, MODEL_OUTPUT_PATH)
print(f"\n[SUKSES] Model berhasil disimpan ke: '{MODEL_OUTPUT_PATH}'")
print("         Server FastAPI siap menggunakan model ini untuk prediksi!")

import numpy as np
import soundfile as sf

def create_synthetic_beat(filename="test_beat.wav", bpm=120, duration_sec=4):
    print(f"Membuat file audio buatan: {filename}...")
    sr = 22050 # Sample rate
    
    # Membuat kanvas audio kosong selama 4 detik
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = np.zeros_like(t)
    
    # Menghitung jarak antar ketukan
    # 120 BPM = 2 ketukan per detik = 1 ketukan setiap 0.5 detik
    beat_interval = 60.0 / bpm
    
    # Mengisi suara "beep" (frekuensi 440Hz) di setiap titik ketukan
    for i in range(int(duration_sec / beat_interval)):
        start_sample = int(i * beat_interval * sr)
        end_sample = start_sample + int(0.1 * sr) # Durasi beep 100ms
        
        if end_sample < len(audio):
            beep_t = np.linspace(0, 0.1, int(0.1 * sr), endpoint=False)
            audio[start_sample:end_sample] = np.sin(2 * np.pi * 440 * beep_t) # Nada A4
            
    # Menyimpan file sebagai .wav
    sf.write(filename, audio, sr)
    print("Selesai! File test_beat.wav berhasil dibuat di folder Anda.")

if __name__ == "__main__":
    create_synthetic_beat()
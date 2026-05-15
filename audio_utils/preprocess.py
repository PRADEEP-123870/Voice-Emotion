import numpy as np
import librosa
import soundfile as sf
from scipy.io import wavfile

TARGET_SAMPLE_RATE = 16000
PROCESSING_WAV_PATH = "input.wav"


def extract_features(file_name):
    try:
        y, sr = librosa.load(file_name, duration=3, offset=0.5, sr=TARGET_SAMPLE_RATE)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        return mfcc
    except Exception as e:
        print("Error:", e)
        return None


def _load_audio_float(path):
    y, sr = librosa.load(path, sr=TARGET_SAMPLE_RATE, mono=True)
    return y.astype(np.float32), sr


def _trim_silence(y, top_db=25):
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if len(trimmed) > 0 else y


def _normalize_volume(y, target_peak=0.8):
    peak = np.max(np.abs(y))
    if peak < 1e-6:
        return y
    return y / peak * target_peak


def enhance_audio_for_transcription(input_path, output_path):
    try:
        y, sr = _load_audio_float(input_path)
        y = _trim_silence(y)
        y = _normalize_volume(y)

        noise_floor = np.std(y[: min(len(y), sr // 10)]) if len(y) > sr // 10 else 0.0
        if noise_floor > 0:
            y = librosa.effects.preemphasis(y)

        sf.write(output_path, y, sr)
        return True
    except Exception as e:
        print(f"Audio enhancement failed: {e}")
        return False

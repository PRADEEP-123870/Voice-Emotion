import numpy as np
import librosa
from audio_utils.preprocess import TARGET_SAMPLE_RATE


def extract_features_improved(file_name):
    try:
        y, sr = librosa.load(file_name, duration=3, offset=0.5, sr=TARGET_SAMPLE_RATE)

        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

        features = np.concatenate(
            [mfcc, chroma, contrast, np.array([zcr, rms, float(tempo)])]
        )
        return features.astype(np.float32)
    except Exception as e:
        print("Improved feature extraction error:", e)
        return None

import os
import shutil
from pydub import AudioSegment

PROCESSING_WAV_PATH = "input.wav"


def convert_audio_to_wav(input_path, output_path):
    try:
        ext = os.path.splitext(input_path)[1].lower().lstrip(".")
        fmt = ext if ext else "wav"
        audio = AudioSegment.from_file(input_path, format=fmt)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(output_path, format="wav")
        return os.path.exists(output_path) and os.path.getsize(output_path) > 0
    except Exception as e:
        print(f"Conversion error: {e}")
        return False


def validate_audio_file(path):
    try:
        if not path or not os.path.exists(path):
            return False
        if os.path.getsize(path) < 44:
            return False
        with open(path, "rb") as f:
            header = f.read(4)
        return header == b"RIFF"
    except Exception:
        return False


def ensure_wav_format(input_path, output_path=PROCESSING_WAV_PATH):
    try:
        if not os.path.exists(input_path):
            return None

        ext = os.path.splitext(input_path)[1].lower()
        if ext == ".wav" and validate_audio_file(input_path):
            shutil.copy2(input_path, output_path)
            return output_path

        if convert_audio_to_wav(input_path, output_path):
            return output_path
        return None
    except Exception as e:
        print(f"ensure_wav_format error: {e}")
        return None

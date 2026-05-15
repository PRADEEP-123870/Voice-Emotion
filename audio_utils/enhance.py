import os
from audio_utils.preprocess import enhance_audio_for_transcription


def check_and_enhance_audio(input_path):
    base, _ = os.path.splitext(input_path)
    enhanced_path = f"{base}_enhanced.wav"
    if enhance_audio_for_transcription(input_path, enhanced_path):
        return enhanced_path
    return input_path

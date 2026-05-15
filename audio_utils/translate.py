"""Translation utilities for multilingual transcription output."""

# Speech-to-text locale codes (Google Speech Recognition)
STT_LANGUAGES = {
    "auto": "Auto Detect (Hindi, English, Tamil, Telugu, Malayalam, Kannada)",
    "en-US": "English",
    "hi-IN": "Hindi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "ml-IN": "Malayalam",
    "kn-IN": "Kannada",
}

# Translation target codes (deep-translator / Google Translate)
TRANSLATION_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
}

STT_TO_TRANSLATE = {
    "en-US": "en",
    "hi-IN": "hi",
    "ta-IN": "ta",
    "te-IN": "te",
    "ml-IN": "ml",
    "kn-IN": "kn",
}

TRANSLATE_TO_STT = {v: k for k, v in STT_TO_TRANSLATE.items()}

# Backward-compatible alias
SUPPORTED_LANGUAGES = TRANSLATION_LANGUAGES


def get_supported_languages():
    return TRANSLATION_LANGUAGES


def get_stt_languages():
    return STT_LANGUAGES


def stt_code_to_translate_code(stt_code):
    return STT_TO_TRANSLATE.get(stt_code, "en")


def translate_text(text, target_language="en", source_language="auto"):
    if not text or not str(text).strip():
        return text
    try:
        from deep_translator import GoogleTranslator

        return GoogleTranslator(source=source_language, target=target_language).translate(text)
    except Exception as e:
        print(f"Translation error: {e}")
        raise


def translate_to_english(text, source_language="auto"):
    return translate_text(text, "en", source_language)

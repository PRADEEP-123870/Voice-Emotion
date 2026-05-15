from flask import Flask, render_template, request, send_file, send_from_directory, redirect, url_for
import os
import joblib
from audio_utils.record import record_voice
from audio_utils.preprocess import extract_features, enhance_audio_for_transcription
try:
    from audio_utils.preprocess_improved import extract_features_improved
    IMPROVED_MODEL_AVAILABLE = True
except ImportError:
    IMPROVED_MODEL_AVAILABLE = False
from audio_utils.waveform import plot_waveform
from audio_utils.convert import ensure_wav_format, validate_audio_file
from audio_utils.translate import (
    get_stt_languages,
    get_supported_languages,
    TRANSLATION_LANGUAGES,
)
import speech_recognition as sr
import json
from datetime import datetime
from scipy.io import wavfile
import shutil
import uuid
import numpy as np

# Try to import deep learning dependencies
try:
    import tensorflow as tf
    from tensorflow import keras
    from audio_utils.preprocess_deep import extract_features_deep
    DEEP_LEARNING_AVAILABLE = True
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    print("TensorFlow not available. Using traditional model.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "app", "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)


@app.context_processor
def inject_globals():
    return {
        "supported_languages": SUPPORTED_LANGUAGES,
        "translation_languages": TRANSLATION_LANGUAGES,
        "app_build": "multilingual-v3",
    }

model = None
scaler = None
label_encoder = None
model_type = None  # 'improved', 'deep', or 'traditional'
model_load_error = None

# Try to load improved model first (best accuracy without TensorFlow)
try:
    model = joblib.load(os.path.join("model", "emotion_improved_model.pkl"))
    scaler = joblib.load(os.path.join("model", "feature_scaler.pkl"))
    label_encoder = joblib.load(os.path.join("model", "label_encoder_improved.pkl"))
    model_type = 'improved'
    print("Improved model loaded successfully!")
except Exception as e:
    print(f"Improved model not found: {e}")

# Try deep learning model if improved not available
if model is None and DEEP_LEARNING_AVAILABLE:
    try:
        model = keras.models.load_model(os.path.join("model", "emotion_cnn_model.h5"))
        label_encoder = joblib.load(os.path.join("model", "label_encoder.pkl"))
        model_type = 'deep'
        print("Deep learning model loaded successfully!")
    except Exception as e:
        print(f"Deep learning model not found: {e}")

# Fallback to traditional model
if model is None:
    try:
        model = joblib.load(os.path.join("model", "emotion_model.pkl"))
        model_type = 'traditional'
        print("Traditional model loaded successfully!")
    except Exception as e:
        model_load_error = f"Model loading error: {str(e)}. Please train a model first."
        print(f"Model loading error: {model_load_error}")

HISTORY_FILE = "history.json"
AUDIO_DIR = os.path.join("static", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

UPLOAD_FOLDER = os.path.join('data', 'user_uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

PROCESSING_WAV_PATH = "input.wav" 

SUPPORTED_LANGUAGES = get_stt_languages()
STT_FALLBACK_ORDER = ["hi-IN", "en-US", "ta-IN", "te-IN", "ml-IN", "kn-IN"]


def transcribe_speech(recognizer, audio_data, selected_language):
    """Transcribe using selected language, or auto-try all Indian languages."""
    if selected_language == "auto":
        try_order = STT_FALLBACK_ORDER
    else:
        try_order = [selected_language] + [
            lang for lang in STT_FALLBACK_ORDER if lang != selected_language
        ]

    results = []
    for lang in try_order:
        try:
            text = recognizer.recognize_google(audio_data, language=lang)  # type: ignore
            if text and str(text).strip():
                results.append((str(text).strip(), lang))
                if selected_language != "auto":
                    label = SUPPORTED_LANGUAGES.get(lang, lang)
                    return text.strip(), lang, label
        except sr.UnknownValueError:
            continue
        except sr.RequestError:
            raise

    if not results:
        return (
            "Could not understand audio. Speak clearly and pick the correct language, or use Auto Detect.",
            None,
            "Unknown",
        )

    text, lang = max(results, key=lambda item: len(item[0]))
    label = SUPPORTED_LANGUAGES.get(lang, lang)
    if selected_language == "auto":
        label = f"{label} (auto-detected)"
    return text, lang, label


@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def get_audio_properties(filepath):
    """Retrieves audio properties for display."""
    try:
        rate, data = wavfile.read(filepath)
        duration = data.shape[0] / rate
        channels = 1 if len(data.shape) == 1 else data.shape[1]
        return {
            'sample_rate': rate,
            'channels': channels,
            'duration': round(duration, 2),
            'format': 'WAV'
        }
    except Exception:
        return None

@app.route("/", methods=["GET", "POST"])
@app.route("/upload", methods=["GET", "POST"])
def index():
    page = "upload" if request.path.rstrip("/").endswith("upload") else "home"
    return _handle_index(active_page=page)


def _handle_index(active_page="home"):
    emotion = None
    features = None
    transcription = None
    detected_language = None
    selected_language_label = None
    audio_available = False
    audio_props = None
    audio_filename = None
    
    if model_load_error:
        emotion = f"Model loading error: {model_load_error}"
    
    if request.method == "POST":
        unique_id = uuid.uuid4().hex
        audio_filename = f"audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{unique_id}.wav"
        audio_path_final = os.path.join(AUDIO_DIR, audio_filename)
        
        # Get selected language from form
        selected_language = request.form.get("language", "auto")
        selected_language_label = SUPPORTED_LANGUAGES.get(selected_language, selected_language)
        print(f"[STT] User selected language: {selected_language} ({selected_language_label})")
        
        # --- 1. Handle Recording or Upload ---
        if "record" in request.form:
            # The record_voice function saves directly to PROCESSING_WAV_PATH ("input.wav")
            record_voice(PROCESSING_WAV_PATH)
            
        elif "file" in request.files:
            f = request.files["file"]
            if f and f.filename:
                # Save uploaded file temporarily
                save_path = os.path.join(UPLOAD_FOLDER, f.filename)
                f.save(save_path)
                
                # Convert the uploaded file to the standardized WAV path
                wav_path = ensure_wav_format(save_path)
                
                if not wav_path or not validate_audio_file(wav_path):
                    emotion = "Error: Audio file could not be processed. Please ensure it's a valid audio file."
                    if os.path.exists(save_path): os.remove(save_path)
                
        # --- 2. Process Audio (Prediction and Transcription) ---
        if os.path.exists(PROCESSING_WAV_PATH):
            audio_available = True
            
            # --- Emotion Prediction ---
            try:
                # Extract features based on model type
                if model_type == 'improved' and IMPROVED_MODEL_AVAILABLE:
                    features = extract_features_improved(PROCESSING_WAV_PATH)
                    if features is not None and model is not None and scaler is not None:
                        # Scale features
                        features_scaled = scaler.transform([features])
                        
                        # Predict
                        prediction = model.predict(features_scaled)
                        
                        # Get probability if available
                        if hasattr(model, 'predict_proba'):
                            probabilities = model.predict_proba(features_scaled)[0]
                            confidence = np.max(probabilities)
                            predicted_class = np.argmax(probabilities)
                            emotion_label = label_encoder.inverse_transform([predicted_class])[0]
                            emotion = f"{emotion_label} ({confidence*100:.1f}%)"
                        else:
                            emotion = label_encoder.inverse_transform(prediction)[0]
                    else:
                        emotion = "Prediction failed: Feature extraction error."
                        
                elif model_type == 'deep' and DEEP_LEARNING_AVAILABLE:
                    features = extract_features_deep(PROCESSING_WAV_PATH)
                    if features is not None and model is not None:
                        # Reshape for CNN input
                        features_reshaped = np.expand_dims(features, axis=0)
                        
                        # Predict
                        predictions = model.predict(features_reshaped, verbose=0)
                        predicted_class = np.argmax(predictions[0])
                        confidence = predictions[0][predicted_class]
                        
                        # Decode label
                        emotion = label_encoder.inverse_transform([predicted_class])[0]
                        emotion = f"{emotion} ({confidence*100:.1f}%)"
                    else:
                        emotion = "Prediction failed: Feature extraction error."
                else:
                    # Traditional model
                    features = extract_features(PROCESSING_WAV_PATH)
                    if features is not None and model is not None:
                        if isinstance(features, (list, tuple)) or (hasattr(features, 'ndim') and features.ndim > 0 and features.size > 0):
                            prediction = model.predict([features])
                            emotion = prediction[0]
                        else:
                            emotion = "Prediction failed: Feature vector is empty or malformed."
                    elif model is None:
                        emotion = "Model not loaded. Check model files."
                
                # Generate waveform image (for display)
                plot_waveform(PROCESSING_WAV_PATH)
                
            except Exception as e:
                emotion = f"Prediction failed: {e}"
                features = None

            # --- Speech-to-Text Transcription (CRITICAL SECTION) ---
            audio_props = get_audio_properties(PROCESSING_WAV_PATH)
            
            # Enhance audio for better transcription
            enhanced_path = "input_enhanced.wav"
            enhancement_success = False
            
            print(f"[DEBUG] Starting audio enhancement for: {PROCESSING_WAV_PATH}")
            
            try:
                enhancement_success = enhance_audio_for_transcription(PROCESSING_WAV_PATH, enhanced_path)
                if not enhancement_success:
                    print("[DEBUG] Audio enhancement failed, falling back to original audio")
                else:
                    print(f"[DEBUG] Audio enhancement succeeded, using: {enhanced_path}")
            except Exception as e:
                print(f"[DEBUG] Audio enhancement error: {e}, falling back to original audio")
                enhancement_success = False
            
            # Use enhanced audio if available, otherwise fall back to original
            audio_file_for_stt = enhanced_path if enhancement_success else PROCESSING_WAV_PATH
            
            print(f"[DEBUG] Using audio file for STT: {audio_file_for_stt}")
            
            # Initialize Recognizer with robustness settings
            recognizer = sr.Recognizer()
            recognizer.energy_threshold = 400  # Lowered for quieter speech
            recognizer.pause_threshold = 0.8  # Increased tolerance for pauses
            
            if audio_props and audio_props['duration'] > 0:
                try:
                    with sr.AudioFile(audio_file_for_stt) as source:
                        # Explicitly read the entire duration of the audio file
                        audio_data = recognizer.record(source, duration=audio_props['duration'])
                        
                        try:
                            transcription, _detected_code, detected_language = transcribe_speech(
                                recognizer, audio_data, selected_language
                            )
                            print(f"[STT] Result ({detected_language}): {transcription[:80]}...")
                        except sr.RequestError as e:
                            print(f"STT Request Error: {e}")
                            transcription = f"Speech service error: {e}. Check internet connection."
                            detected_language = "Service Error"
                        except Exception as e:
                            print(f"STT Unexpected Error: {e}")
                            transcription = f"Transcription error: {e}"
                            detected_language = "Error"

                except Exception as e:
                    print(f"STT Audio File Read Error: {e}")
                    transcription = f"Error reading audio file for STT: {e}"
                    detected_language = "File Error"
                finally:
                    # Cleanup: Remove enhanced temporary file
                    if enhancement_success and os.path.exists(enhanced_path):
                        try:
                            os.remove(enhanced_path)
                        except Exception as e:
                            print(f"Warning: Could not remove temporary enhanced audio file: {e}")

            else:
                transcription = "Error: Audio file is empty or corrupted."
                detected_language = "File Error"
            
            # --- Finalize and Save History ---
            if features is not None and emotion is not None:
                if transcription is None:
                    transcription = "Transcription failed/empty."
                    
                # Copy the processed file to the final history path
                shutil.copy(PROCESSING_WAV_PATH, audio_path_final)

                record = {
                    "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": audio_filename,
                    "emotion": emotion,
                    "transcription": transcription,
                    "language": detected_language,  # Add language information
                    "selected_language": selected_language  # Store the user-selected language
                }
                
                if os.path.exists(HISTORY_FILE):
                    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                        history = json.load(f)
                else:
                    history = []
                history.insert(0, record)
                with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2)


        if transcription is None:
            transcription = "No audio recorded or processed yet."
            
    # GET request response
    return render_template(
        "index.html",
        emotion=emotion,
        transcription=transcription,
        audio_available=audio_available,
        audio_props=audio_props,
        active_page=active_page,
        audio_filename=audio_filename,
        detected_language=detected_language,
        selected_language_label=selected_language_label,
        supported_languages=SUPPORTED_LANGUAGES,
        translation_languages=TRANSLATION_LANGUAGES,
    )

@app.route("/audio/<filename>")
def audio(filename):
    return send_from_directory(AUDIO_DIR, filename)

@app.route("/history")
def history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []
    return render_template(
        "history.html",
        active_page="history",
        history=history,
        supported_languages=SUPPORTED_LANGUAGES,
        translation_languages=TRANSLATION_LANGUAGES,
    )

@app.route("/analytics")
def analytics():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []
    emotion_counts = {}
    for record in history:
        emotion = record.get("emotion", "Unknown")
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    return render_template("analytics.html", active_page="analytics", emotion_counts=emotion_counts)

@app.route("/settings")
def settings():
    return render_template(
        "settings.html",
        active_page="settings",
        supported_languages=SUPPORTED_LANGUAGES,
        translation_languages=TRANSLATION_LANGUAGES,
    )

@app.route("/translate", methods=["POST"])
def translate_text():
    """API endpoint for translating text"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        target_language = data.get("target_language", "en")
        source_language = data.get("source_language", "auto")

        if not text:
            return {"error": "No text provided"}, 400

        if target_language not in TRANSLATION_LANGUAGES:
            return {"error": f"Unsupported language: {target_language}"}, 400

        try:
            from audio_utils.translate import translate_text as translate_func
            translated = translate_func(text, target_language, source_language)
            return {
                "translated_text": translated,
                "target_language": target_language,
                "target_language_name": TRANSLATION_LANGUAGES.get(target_language, target_language),
            }
        except Exception as translate_error:
            # Log the error for debugging
            print(f"Translation error: {translate_error}")
            # Return a more user-friendly error message
            return {"error": "Translation service temporarily unavailable. Please try again."}, 500
                
    except Exception as e:
        return {"error": str(e)}, 500

@app.route("/delete_history/<int:index>", methods=["POST"])
def delete_history(index):
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
        if 0 <= index < len(history):
            audio_file = history[index].get("filename")
            if audio_file:
                audio_path = os.path.join(AUDIO_DIR, audio_file)
                if os.path.exists(audio_path):
                    os.remove(audio_path)
            history.pop(index)
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
    return redirect(url_for("history"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Open in browser: http://127.0.0.1:{port}")
    app.run(debug=True, port=port, use_reloader=False)
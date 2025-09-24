# transcribe_and_sentiment.py
import os
import azure.cognitiveservices.speech as speechsdk
from azure.core.credentials import AzureKeyCredential
from azure.ai.textanalytics import TextAnalyticsClient

# === config (use env vars) ===
SPEECH_KEY = os.environ.get("SPEECH_KEY")
SPEECH_REGION = os.environ.get("SPEECH_REGION")   # ex: "brazilsouth"
LANGUAGE_KEY = os.environ.get("LANGUAGE_KEY")
LANGUAGE_ENDPOINT = os.environ.get("LANGUAGE_ENDPOINT")
AUDIO_FILE = "audio.wav"   # coloque seu arquivo

# === transcrição (Speech SDK) ===
speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
audio_input = speechsdk.AudioConfig(filename=AUDIO_FILE)
recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_input)
result = recognizer.recognize_once()  # para arquivo curtinho; para longos usar batch/long-running APIs

if result.reason == speechsdk.ResultReason.RecognizedSpeech:
    text = result.text
    print("TRANSCRITO:", text)
else:
    print("Transcription failed:", result.reason)
    text = ""

# === análise de sentimento (Language SDK) ===
if text:
    ta_client = TextAnalyticsClient(endpoint=LANGUAGE_ENDPOINT, credential=AzureKeyCredential(LANGUAGE_KEY))
    docs = [text]
    response = ta_client.analyze_sentiment(docs)[0]
    print("\n=== SENTIMENT DOCUMENT ===")
    print("Overall sentiment:", response.sentiment)
    print("Confidence scores:", response.confidence_scores)
    print("\nPer-sentence:")
    for s in response.sentences:
        print(f"- ({s.sentiment}) {s.text}  [scores: {s.confidence_scores}]")

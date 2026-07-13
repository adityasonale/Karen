import speech_recognition as sr
from settings import STT_SERVICE
from llm.providers.groq import Groq

def Listen():
    recognize = sr.Recognizer()
    with sr.Microphone() as source:
        recognize.pause_threshold = 1
        recognize.adjust_for_ambient_noise(source, duration=0.5)
        print("Listening...")
        audio = recognize.listen(source)

    with open("session_store/debug_audio.wav", "wb") as f:
        f.write(audio.get_wav_data())

    try:
        print("Recognizing...")

        if STT_SERVICE == "groq":
            result = Groq().speech_to_text(audio.get_wav_data(), {"language": "en"})
            if not result["success"]:
                raise RuntimeError(result["error"])
            query = result["text"]
        else:
            query = recognize.recognize_google(audio, language='en-in')

        print(f"User: {query}\n")

    except Exception as e:
        print(f"[Listen] error: {e!r}")
        print("Say that again please...")
        return ""

    return query

import os
import pyttsx3
import asyncio
# from gtts import gTTS
import simpleaudio as sa

from settings import VOICE

class Speaker:
    def __init__(self):
        self.engine_name = VOICE['engine']

        if self.engine_name == "pyttsx3":
            self.engine = pyttsx3.init('sapi5')
            voices = self.engine.getProperty('voices')

            voice_index = VOICE['pyttsx3']['voice_index']
            rate = VOICE['pyttsx3']['rate']

            self.engine.setProperty('voice', voices[voice_index].id)
            self.engine.setProperty('rate', rate)

    # -------- PYTTSX3 --------
    def _speak_pyttsx3(self, text):
        self.engine.say(text)
        self.engine.runAndWait()

    # -------- EDGE STREAMING (NO FILE) --------
    async def _speak_edge(self, text):
        communicate = edge_tts.Communicate(text, "en-IN-NeerjaNeural")

        audio_bytes = b""

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes += chunk["data"]

        # play audio directly from memory
        play_obj = sa.play_buffer(audio_bytes, 1, 2, 24000)
        play_obj.wait_done()

    # -------- MAIN SWITCH --------
    def speak(self, text):
        print("Karen:", text)
        
        if VOICE['speak'] == False:
            return
        
        if self.engine_name == "pyttsx3":
            self._speak_pyttsx3(text)

        elif self.engine_name == "edge":
            asyncio.run(self._speak_edge(text))

        elif self.engine_name == "gtts":
            self._speak_gtts(text)

        else:
            raise ValueError("Unsupported TTS engine")
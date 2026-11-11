import os
import asyncio
import re

from settings import VOICE
from utils.logger import get_logger

logger = get_logger(__name__)

class Speaker:
    def __init__(self):
        self.engine_name = VOICE['engine']
        
        if self.engine_name == "pocket" and VOICE['speak'] == True:
            self._load_tts_model()

        if self.engine_name == "pyttsx3":
            import pyttsx3
            self.engine = pyttsx3.init('sapi5')
            voices = self.engine.getProperty('voices')
            rate = VOICE['pyttsx3']['rate']

            voice_name = VOICE['pyttsx3'].get('voice_name')
            if voice_name:
                matched = next((v for v in voices if voice_name.lower() in v.name.lower()), None)
                selected_voice = matched.id if matched else voices[0].id
            else:
                voice_index = VOICE['pyttsx3'].get('voice_index', 0)
                selected_voice = voices[voice_index].id

            self.engine.setProperty('voice', selected_voice)
            self.engine.setProperty('rate', rate)

    def _load_tts_model(self):

        if self.engine_name != "pocket":
            self.tts_model = None
            self.voice_state = None
            return

        from pocket_tts import TTSModel
        self.tts_model = TTSModel.load_model("english")
        wav_path = VOICE['pocket']['wav_file_path']
        self.voice_state = self.tts_model.get_state_for_audio_prompt(wav_path)

    def _speak_pocket(self, text):
        if self.tts_model is None:
            raise ValueError("TTS model not loaded")
        
        # Only chunk if text is long enough (adjust threshold as needed)
        if len(text) > 150:
            chunks = re.split(r'(?<=[.!?])\s+', text)
        else:
            chunks = [text]
        
        for chunk in chunks:
            if not chunk.strip():
                continue

            audio = self.tts_model.generate_audio(self.voice_state, chunk)
            import scipy.io.wavfile as scf
            import winsound
            scf.write("session_store/output.wav", self.tts_model.sample_rate, audio.numpy())
            winsound.PlaySound("session_store/output.wav", winsound.SND_FILENAME)

    # -------- PYTTSX3 --------
    def _speak_pyttsx3(self, text):
        self.engine.say(text)
        self.engine.runAndWait()

    # -------- EDGE STREAMING (NO FILE) --------
    async def _speak_edge(self, text):
        import edge_tts
        import simpleaudio as sa
        communicate = edge_tts.Communicate(text, "en-IN-NeerjaNeural")

        audio_bytes = b""

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes += chunk["data"]

        play_obj = sa.play_buffer(audio_bytes, 1, 2, 24000)
        play_obj.wait_done()

    # -------- MAIN SWITCH --------
    def speak(self, text):
        logger.info("Karen: %s", text)

        if VOICE['speak'] == False:
            return
        
        if self.engine_name == "pyttsx3":
            self._speak_pyttsx3(text)

        elif self.engine_name == "edge":
            asyncio.run(self._speak_edge(text))

        elif self.engine_name == "gtts":
            self._speak_gtts(text)

        elif self.engine_name == "pocket":
            self._speak_pocket(text)

        else:
            raise ValueError("Unsupported TTS engine")
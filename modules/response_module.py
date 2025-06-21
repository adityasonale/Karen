import pyttsx3

def Speak(audio, speed=180):
    engine  = pyttsx3.init('sapi5')
    voices = engine.getProperty('voices')
    engine.setProperty('voice',voices[1].id)
    engine.setProperty('rate', speed)
    print("Karen: ",audio)
    engine.say(audio)
    engine.runAndWait()
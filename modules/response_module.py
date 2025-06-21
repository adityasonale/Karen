import pyttsx3

<<<<<<< HEAD
def Speak(audio):
    engine  = pyttsx3.init('sapi5')
    voices = engine.getProperty('voices')
    engine.setProperty('voice',voices[1].id)
=======
def Speak(audio, speed=180):
    engine  = pyttsx3.init('sapi5')
    voices = engine.getProperty('voices')
    engine.setProperty('voice',voices[1].id)
    engine.setProperty('rate', speed)
>>>>>>> v3-dev
    print("Karen: ",audio)
    engine.say(audio)
    engine.runAndWait()
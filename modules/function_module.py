import datetime
from modules.response_module import Speak
import webbrowser
import time
import psutil
import discord
import asyncio
from settings import SystemConfig

def Time():
    strTime = datetime.datetime.now().strftime("%H:%M:%S")
    Speak(f"Sir, the time is {strTime}")
    return f"Sir, the time is {strTime}"

def Date():
    date = datetime.date.today()
    # Speak(f"Its {date}")
    Speak(f"{date}")
    return f"{date}"

def Google():
    webbrowser.open("google.com")

def Youtube():
    # Speak("Opening YouTube...")
    webbrowser.open("www.youtube.com")

def StackOverflow():
    # Speak("Opening Stackoverflow...")
    webbrowser.open("stackoverflow.com")

def Bye():
    time.sleep(2)
    exit()

def BatteryLevel():
    battery = psutil.sensors_battery()
    sec_left = battery.secsleft
    time_left = datetime.timedelta(seconds=sec_left)
    time_obj = str(time_left)
    time_obj = time_obj[8:]

    Speak(f"current Battery percentage is {battery.percent}")

    # print("Battery left : ", convertTime(battery.secsleft))

    Speak(f"Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes")

    if battery.percent <= 33 and battery.power_plugged == False:
        Speak("Requesting you to please plug in")
        return f"current Battery percentage is {battery.percent} \n Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes \n Requesting you to please plug in"
    else:
        Speak("Power is Plugged In")
        return f"current Battery percentage is {battery.percent} \n Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes \n Power is Plugged In"


def activate_gesture_recognition():
    print(f"gesture recognition activated")
    with open(r"D:\vs code\python\DeepLearning\Projects\Karen\v2\external functions\gesture.py", "r") as file:
        script = file.read()
    exec(script)
    
def deactivate_gesture_recognition():
    print(f"gesture recognition deactivated")

def Battery_status():
    while True:
        battery = psutil.sensors_battery()
        if battery.percent <=33 and battery.power_plugged == False:
            Speak("Sir your battery is below 33 percent")
            Speak("Requesting you to please plug in")
        time.sleep(900)

def activate_bot():
    return "activate-bot-mode"

def deactivate_bot():
    return "deactivate-bot-mode"

def FunctionExecution(intent):
    response = None
    if intent == 'date':
        response = Date()

    elif intent == 'time':
        response = Time()

    elif intent == 'google':
        response = Google()

    elif intent == 'youtube':
        response = Youtube()

    elif intent == 'stackoverflow':
        response = StackOverflow()

    # elif intent == 'chatbot_goodbye':
    #     Bye()

    elif intent == 'battery_level':
        response = BatteryLevel()

    elif intent == 'switch_to_bot_mode':
        response = activate_bot()

    elif intent == 'deactivate_bot_mode':
        response = deactivate_bot()

    return response
from datetime import datetime, timedelta
from modules.response_module import Speaker
from database.database import SessionLocal
from database.models import Reminder

import webbrowser
import time
import psutil

def Time():
    speaker = Speaker()
    strTime = datetime.datetime.now().strftime("%H:%M:%S")
    speaker.speak(f"Sir, the time is {strTime}")
    return f"Sir, the time is {strTime}"

def Date():
    speaker = Speaker()
    date = datetime.date.today()
    speaker.speak(f"{date}")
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
    speaker = Speaker()
    battery = psutil.sensors_battery()
    sec_left = battery.secsleft
    time_left = datetime.timedelta(seconds=sec_left)
    time_obj = str(time_left)
    time_obj = time_obj[8:]

    speaker.speak(f"current Battery percentage is {battery.percent}")

    # print("Battery left : ", convertTime(battery.secsleft))

    speaker.speak(f"Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes")

    if battery.percent <= 33 and battery.power_plugged == False:
        speaker.speak("Requesting you to please plug in")
        return f"current Battery percentage is {battery.percent} \n Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes \n Requesting you to please plug in"
    else:
        speaker.speak("Power is Plugged In")
        return f"current Battery percentage is {battery.percent} \n Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes \n Power is Plugged In"


def activate_gesture_recognition():
    print(f"gesture recognition activated")
    with open(r"D:\vs code\python\DeepLearning\Projects\Karen\v2\external functions\gesture.py", "r") as file:
        script = file.read()
    exec(script)
    
def deactivate_gesture_recognition():
    print(f"gesture recognition deactivated")

def Battery_status():
    speaker = Speaker()
    while True:
        battery = psutil.sensors_battery()
        if battery.percent <=33 and battery.power_plugged == False:
            speaker.speak("Sir your battery is below 33 percent")
            speaker.speak("Requesting you to please plug in")
        time.sleep(900)

def activate_bot():
    return "activate-bot-mode"

def deactivate_bot():
    return "deactivate-bot-mode"

def create_reminder(title, description, due_date, user_id="user_admin"):
    # Add a sample reminder
    db = SessionLocal()

    reminder = Reminder(
        user_id = user_id,
        title = title,
        description = description,
        due_time="temp"
    )

    db.add(reminder)
    db.commit()
    print("Reminder added!")

    # Verify
    for r in db.query(Reminder).all():
        print(f"[{r.id}] {r.title} - due {r.due_time}")

    db.close()
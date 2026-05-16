from datetime import datetime, date, timedelta
import psutil

from modules.response_module import Speaker


def Time() -> str:
    speaker = Speaker()
    str_time = datetime.now().strftime("%H:%M:%S")
    speaker.speak(f"Sir, the time is {str_time}")
    return f"Sir, the time is {str_time}"


def Date() -> str:
    speaker = Speaker()
    today = date.today().strftime("%B %d, %Y")
    speaker.speak(today)
    return today


def BatteryLevel() -> str:
    speaker = Speaker()
    battery = psutil.sensors_battery()
    sec_left = battery.secsleft
    time_left = timedelta(seconds=sec_left)
    time_obj = str(time_left)[8:]

    percent_msg = f"Current battery percentage is {battery.percent}%."
    time_msg = f"Battery left for {time_obj[:2]} hours and {time_obj[3:5]} minutes."

    speaker.speak(percent_msg)
    speaker.speak(time_msg)

    if battery.percent <= 33 and not battery.power_plugged:
        plug_msg = "Requesting you to please plug in."
        speaker.speak(plug_msg)
        return f"{percent_msg} {time_msg} {plug_msg}"
    else:
        plugged_msg = "Power is plugged in."
        speaker.speak(plugged_msg)
        return f"{percent_msg} {time_msg} {plugged_msg}"

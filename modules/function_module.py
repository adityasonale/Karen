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

# def BotMode(intent):

#     async def stop_bot():
#         # This function stops the bot asynchronously
#         await client.close()


#     async def run_bot():
#         try:
#             # Run the bot asynchronously, waiting for it to start
#             client.run(SystemConfig.DISCORD_BOT_TOKEN) 
#         except KeyboardInterrupt:
#             # Handle bot shutdown on a keyboard interrupt
#             print("Shutting down bot...")
#             await client.close()
#         except Exception as e:
#             # Handle any other exceptions that might occur
#             print(f"An error occurred: {e}")
#             await client.close()

#     client = discord.Client(intents=discord.Intents.default())

#     @client.event
#     async def on_ready():
#         print('Hello {0.user}!'.format(client))
#         await client.change_presence(activity=discord.Game('_scan help'))

#     if intent == 'switch_to_bot_mode':
#         asyncio.run(run_bot())

#     if intent == 'deactivate_bot_mode':
#         asyncio.run(stop_bot())


def FunctionExecution(intent):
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

    # elif intent == 'switch_to_bot_mode':
    #     response = BotMode('switch_to_bot_mode')

    # elif intent == 'deactivate_bot_mode':
    #     response = BotMode('deactivate_bot_mode')

    # elif intent == 'deactivate_gesture_recognition':
    #     deactivate_gesture_recognition()
    
    # elif intent == 'activate_gesture_recognition':
    #     activate_gesture_recognition()
    return response
import discord
from modules.function_module import FunctionExecution
from karen import Karen
import os
from dotenv import load_dotenv

load_dotenv()

class DiscordBot:
  def __init__(self, model:Karen):
    self.client = discord.Client(intents=discord.Intents.default())
    self.chatbot =  model
    
    # Register event handlers
    self.client.event(self.on_ready)
    self.client.event(self.on_message)

  async def on_ready(self):
    print(f'Hello {self.client.user}!')
    await self.client.change_presence(activity=discord.Game('_scan help'))

  async def on_message(self, message):
    # Ignore messages from the bot itself to prevent loops
    if message.author == self.client.user:
      return

    query = message.content
    message_author = message.author

    if query.lower() in ['exit', 'quit']:
      print("Exiting Bot Mode...")
      await self.client.close()  # Close the bot gracefully
      return

    intent, functional = self.chatbot.predict_intent(query)
    response = self.chatbot.get_intent_response(intent)

    print(f"Karen : {response}")
    await message.channel.send(response)

    if intent == 'deactivate_bot_mode':
      await self.client.close()
      return

    elif intent == 'switch_to_bot_mode':
      await message.channel.send("Already on Bot Mode")
      functional = False

    if functional:
      response_functional = FunctionExecution(intent)
      if response_functional is not None:
        await message.channel.send(response_functional)

  def run(self):
    self.client.run(os.getenv('DISCORD_BOT_TOKEN'))
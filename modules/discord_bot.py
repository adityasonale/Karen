import discord
import os
from dotenv import load_dotenv
from modules.function_module import FunctionExecution
from utils import preprocess_response  # Assuming you have a utility function
from llm.model import load_llm
from llm.chains import conversation_chain  # Assuming you have these functions

load_dotenv()

class DiscordBot:
    def __init__(self):
        print("Loading LLM...")
        self.model = load_llm()
        print("LLM Loading Successful...")
        self.llm_chain = conversation_chain(self.model)

        self.client = discord.Client(intents=discord.Intents.default())

        # Register event handlers
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

    async def on_ready(self):
        print(f'Logged in as {self.client.user}!')
        await self.client.change_presence(activity=discord.Game('_scan help'))

    async def on_message(self, message):
        if message.author == self.client.user:
            return

        query = message.content.strip()

        if query.lower() in ['exit', 'quit']:
            print("Exiting Chat Mode...")
            await self.client.close()
            return

        try:
            # response = self.llm_chain.invoke({"query": query})
            response = self.llm_chain.invoke({"query": query, "memory":""})
            processed_response = preprocess_response(response['text'])

            print(f"Karen: {processed_response}")
            await message.channel.send(processed_response)

        except Exception as e:
            print(f"Error: {e}")
            await message.channel.send("Oops! Something went wrong.")

    def run(self):
        discord_bot_token = os.getenv("DISCORD_BOT_TOKEN")
        self.client.run(discord_bot_token)

import discord
import os
from dotenv import load_dotenv

load_dotenv()

class DiscordBot:
    def __init__(self, graph):
        self.graph = graph
        self.client = discord.Client(intents=discord.Intents.default())

        # Register event handlers
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

        self.allowed_users = set(map(int, os.getenv("ALLOWED_USERS", "").split(",")))

    async def on_ready(self):
        print(f'Logged in as {self.client.user}!')
        await self.client.change_presence(activity=discord.Game('_scan help'))

    async def on_message(self, message):
        if message.author == self.client.user:
            return
        
        if message.author.id not in self.allowed_users:
            print(f"Unauthorized access attempt by {message.author} ({message.author.id})")
            return


        query = message.content.strip()

        if query.lower() in ['exit', 'quit']:
            print("Exiting Chat Mode...")
            await self.client.close()
            return

        try:
            # response = self.llm_chain.invoke({"query": query})
            response = self.graph.invoke(
                config={"thread_id": "session-002"},
                input={"query": query}
            )

            print(f"Karen: {response['response']}")
            await message.channel.send(response['response'])

        except Exception as e:
            print(f"Error: {e}")
            await message.channel.send("Oops! Something went wrong.")

    def run(self):
        discord_bot_token = os.getenv("DISCORD_BOT_TOKEN")
        self.client.run(discord_bot_token)

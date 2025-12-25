import discord
import json
from settings import ALLOWED_USERS, DISCORD_BOT_TOKEN
from langgraph_module.builders import build_graph
from core.assistant import VirtualAssistant

class DiscordBot:
    def __init__(self, config):
        self.graph = build_graph(prod=False, mode='chat')
        self.client = discord.Client(intents=discord.Intents.default())
        self.assistant = VirtualAssistant(config)

        # Register event handlers
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

        self.allowed_users = set(map(int, json.loads(ALLOWED_USERS)))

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

            print(f"User: {query}")
            print(f"Karen: {response['response']}")
            await message.channel.send(response['response'])

        except Exception as e:
            print(f"Error: {e}")
            await message.channel.send("Oops! Something went wrong.")

    def run(self):
        self.client.run(DISCORD_BOT_TOKEN)
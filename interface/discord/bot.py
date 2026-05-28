import discord
import json
import redis
from settings import ALLOWED_USERS, DISCORD_BOT_TOKEN, CELERY_BROKER_URL

class DiscordBot:
    def __init__(self, container):
        self.graph = container.assistant.graph
        self.client = discord.Client(intents=discord.Intents.default())
        self.allowed_users = set(map(int, json.loads(ALLOWED_USERS)))

        # Register event handlers
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

    async def on_ready(self):
        print(f'Logged in as {self.client.user}!')
        await self.client.change_presence(activity=discord.Game('_scan help'))

    async def on_message(self, message):
        if message.author == self.client.user:
            return

        if message.author.id not in self.allowed_users:
            print(f"Unauthorized access attempt by {message.author} ({message.author.id})")
            return

        # Track last active channel for reminder notifications
        r = redis.from_url(CELERY_BROKER_URL)
        r.set("discord_channel_id", str(message.channel.id))

        query = message.content.strip()

        if query.lower() in ['exit', 'quit']:
            print("Exiting Chat Mode...")
            await self.client.close()
            return

        try:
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
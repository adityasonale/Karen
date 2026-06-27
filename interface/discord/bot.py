import discord
import json
import redis
from settings import ALLOWED_USERS, DISCORD_BOT_TOKEN, CELERY_BROKER_URL
from utils.logger import get_logger

logger = get_logger(__name__)

class DiscordBot:
    def __init__(self, container):
        self.graph = container.assistant.graph
        self.client = discord.Client(intents=discord.Intents.default())
        self.allowed_users = set(map(int, json.loads(ALLOWED_USERS)))

        # Register event handlers
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

    async def on_ready(self):
        logger.info("Discord bot logged in as %s", self.client.user)
        await self.client.change_presence(activity=discord.Game('_scan help'))

    async def on_message(self, message):
        if message.author == self.client.user:
            return

        if message.author.id not in self.allowed_users:
            logger.warning("Unauthorized access attempt by %s (%s)", message.author, message.author.id)
            return

        # Track last active channel for reminder notifications
        r = redis.from_url(CELERY_BROKER_URL)
        r.set("discord_channel_id", str(message.channel.id))

        query = message.content.strip()

        if query.lower() in ['exit', 'quit']:
            logger.info("Exiting Discord chat mode.")
            await self.client.close()
            return

        try:
            response = self.graph.invoke(
                config={"thread_id": "session-002", "recursion_limit": 10},
                input={"query": query}
            )

            logger.info("User: %s", query)
            logger.info("Karen: %s", response['response'])
            await message.channel.send(response['response'])

        except Exception as e:
            logger.error("Error handling Discord message: %s", e, exc_info=True)
            await message.channel.send("Oops! Something went wrong.")

    def run(self):
        self.client.run(DISCORD_BOT_TOKEN)
import asyncio
import discord
import json
import redis
from langgraph.types import Command
from settings import ALLOWED_USERS, DISCORD_BOT_TOKEN, CELERY_BROKER_URL
from utils.logger import get_logger

logger = get_logger(__name__)

class DiscordBot:
    def __init__(self, container):
        self.graph = container.assistant.graph
        self.client = discord.Client(intents=discord.Intents.default())
        self.allowed_users = set(map(int, json.loads(ALLOWED_USERS)))

        self.pending_interrupts: set[str] = set()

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
        
        thread_id = "session-002"
        config = {"configurable": {"thread_id": thread_id, "recursion_limit": 10}}
        loop = asyncio.get_event_loop()

        try:
            if thread_id and self.pending_interrupts:
                invoke_input = Command(resume=query)
                self.pending_interrupts.discard(thread_id)
            else:
                invoke_input = {"query": query}

            result = await loop.run_in_executor(
                None, lambda: self.graph.invoke(invoke_input, config=config)
            )

            if result.get("__interrupt__"):
                question = result["__interrupt__"][0].value.get("question", "Approve this action? (yes/no)")
                self.pending_interrupts.add(thread_id)
                await message.channel.send(question)
                return

            logger.info("User: %s", query)
            logger.info("Karen: %s", result['response'])
            await message.channel.send(result['response'])

        except Exception as e:
            logger.error("Error handling Discord message: %s", e, exc_info=True)
            await message.channel.send("Oops! Something went wrong.")

    def run(self):
        self.client.run(DISCORD_BOT_TOKEN)
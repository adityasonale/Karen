from notifications.base import BaseNotificationChannel
from settings import DISCORD_WEBHOOK_URL as webhook_url
from utils.logger import get_logger

logger = get_logger(__name__)

import requests

class DiscordNotificationChannel(BaseNotificationChannel):
    def __init__(self):
        self.webhook_url = webhook_url

    def send_notification(self, notification):

        payload = {
            "content": (
                f"**Notification:**\n{notification.title}**\n\n"
                f"{notification.message}**\n\n"
            )
        }

        logger.info(f"Sending Discord notification: {notification.title}")
        requests.post(self.webhook_url, json=payload)
        logger.info(f"Discord notification sent: {notification.title}")
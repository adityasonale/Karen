from notifications.base import BaseNotificationChannel
from settings import DISCORD_WEBHOOK_URL as webhook_url
from utils.logger import get_logger

logger = get_logger(__name__)

import requests

class DiscordNotificationChannel(BaseNotificationChannel):
    def __init__(self):
        self.webhook_url = webhook_url

    def send_notification(self, notification):

        content = f"**{notification.title}**"
        if notification.message:
            content += f"\n{notification.message}"

        logger.info(f"Sending Discord notification: {notification.title}")
        response = requests.post(self.webhook_url, json={"content": content}, timeout=10)
        if response.ok:
            logger.info(f"Discord notification sent: {notification.title}")
        else:
            logger.error(f"Discord notification failed ({response.status_code}): {notification.title} — {response.text[:200]}")
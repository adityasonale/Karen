from notifications.models import Notification
from notifications.discord_notification import DiscordNotificationChannel

class NotificationManager:
    def __init__(self):
        self.channels = {
            "discord": DiscordNotificationChannel(),
        }

    def notify(self, title, message, channels):

        notification = Notification(
            title=title,
            message=message,
            severity="info"
        )

        for channel in channels:
            self.channels[channel].send_notification(notification)

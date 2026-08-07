from notifications.models import Notification
from notifications.discord_notification import DiscordNotificationChannel

class NotificationService:
    def __init__(self):
        self.channels = {
            "discord": DiscordNotificationChannel(),
        }

    def notify(self, title, message, severity, channels):

        notification = Notification(
            title=title,
            message=message,
            severity=severity
        )

        for channel in channels:
            self.channels[channel].send_notification(notification)

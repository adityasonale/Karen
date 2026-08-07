from notifications.email_notification import EmailNotificationChannel
from notifications.discord_notification import DiscordNotificationChannel

from notifications.models import Notification

class NotificationService:
    def __init__(self):
        self.channels = {
            "discord": DiscordNotificationChannel(),
            "email": EmailNotificationChannel()
        }

    def notify(self, title, message, severity, channels):

        notification = Notification(
            title=title,
            message=message,
            severity=severity
        )

        for channel in channels:
            self.channels[channel].send_notification(notification)

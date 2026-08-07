from notifications.base import BaseNotificationChannel

import settings
from utils.logger import get_logger

logger = get_logger(__name__)

import requests

class EmailNotificationChannel(BaseNotificationChannel):
    def send_notification(self, notification):

        payload = {
            "subject": f"Notification from Karen: {notification.title}",
            "body": notification.message,
            "to": "adityasonale28@gmail.com"
        }

        logger.info(f"Sending Email notification: {notification.title}")
        try:
            response = requests.post("http://localhost:8200/send-email", json=payload, headers={"Authorization": f"Bearer {settings.VERONICA_API_KEY}"})
            response.raise_for_status()
            logger.info(f"Email notification sent: {notification.title}")
        except requests.exceptions.ConnectionError:
            logger.error("Failed to send email notification: Veronica server is unavailable")
        except requests.exceptions.HTTPError as e:
            logger.error(f"Failed to send email notification: HTTP {response.status_code} - {e}")
        except Exception as e:
            logger.error(f"Failed to send email notification: {e}")

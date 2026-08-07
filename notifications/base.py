from abc import ABC, abstractmethod
from notifications.models import Notification

class BaseNotificationChannel(ABC):

    @abstractmethod
    def send_notification(self, notification: Notification):
        ...
import threading
from concurrent.futures import ThreadPoolExecutor

class ThreadWorker:
    def __init__(self, max_workers=4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def dispatch(self, fn, *args, **kwargs):
        return self._executor.submit(fn, *args, **kwargs)

    def shutdown(self, wait=False):
        self._executor.shutdown(wait=wait)
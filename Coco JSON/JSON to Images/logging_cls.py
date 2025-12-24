import time

class Logger:
    @classmethod
    def info(cls, msg: str):
        curTime = time.localtime()
        print(f"[{curTime.tm_hour:02}:{curTime.tm_min:02}:{curTime.tm_sec:02}] INFO: {msg}")
    
    @classmethod
    def warning(cls, msg: str):
        curTime = time.localtime()
        print(f"[{curTime.tm_hour:02}:{curTime.tm_min:02}:{curTime.tm_sec:02}] WARN: {msg}")
    
    @classmethod
    def error(cls, msg: str):
        curTime = time.localtime()
        print(f"[{curTime.tm_hour:02}:{curTime.tm_min:02}:{curTime.tm_sec:02}] ERROR: {msg}")

    @classmethod
    def debug(cls, msg: str):
        curTime = time.localtime()
        print(f"[{curTime.tm_hour:02}:{curTime.tm_min:02}:{curTime.tm_sec:02}] DEBUG: {msg}")
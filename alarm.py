import threading
import time
import os

try:
    import winsound
except Exception:
    winsound = None

try:
    import pygame
    pygame.mixer.init()
except Exception:
    pygame = None


class AlarmManager:
    """Non-blocking alarm manager with per-event cooldown.

    Usage:
        alarm = AlarmManager()
        alarm.trigger('phone')
    """

    def __init__(self, cooldown_seconds=5):
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger = {}
        self._lock = threading.Lock()

    def _beep_thread(self, duration=700, repeat=1):
        # duration in ms
        if winsound and os.name == 'nt':
            for _ in range(repeat):
                winsound.Beep(1000, duration)
                time.sleep(0.1)
        elif pygame:
            # generate simple beep with pygame (if provided a wav, play it instead)
            try:
                # try to play a short tone if available
                freq = 1000
                length = int(duration / 1000 * 44100)
                import numpy as np
                arr = (np.sin(2 * np.pi * np.arange(length) * freq / 44100)).astype('float32')
                sound = pygame.sndarray.make_sound((arr * 32767).astype('int16'))
                sound.play()
                time.sleep(duration / 1000.0)
            except Exception:
                pass
        else:
            # fallback: print terminal bell
            for _ in range(repeat):
                print('\a', end='', flush=True)
                time.sleep(0.2)

    def trigger(self, event_name: str, force=False):
        """Trigger alarm for event_name if not in cooldown, non-blocking."""
        now = time.time()
        with self._lock:
            last = self._last_trigger.get(event_name, 0)
            if not force and now - last < self.cooldown_seconds:
                return False
            self._last_trigger[event_name] = now
        th = threading.Thread(target=self._beep_thread, kwargs={'duration': 700, 'repeat': 2}, daemon=True)
        th.start()
        return True

    def set_cooldown(self, seconds: float):
        self.cooldown_seconds = seconds

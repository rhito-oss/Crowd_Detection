import ctypes
import os
import shutil
import subprocess
import sys

ALERT_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "crowd_alert.mp3",
)
ALERT_HOLD_SECONDS = 0.5
EMAIL_CONSECUTIVE_AGITATED = 2
EMAIL_COOLDOWN_SECONDS = 120
_MCI_ALERT_ALIAS = "combine_crowd_alert"


class AlertPersistence:
    def __init__(self, hold_seconds=ALERT_HOLD_SECONDS):
        self.hold_seconds = hold_seconds
        self.agitated_since = None
        self.played = False

    def reset(self):
        self.agitated_since = None
        self.played = False

    def update(self, level, now):
        if level != "AGITATED":
            self.reset()
            return False
        if self.agitated_since is None:
            self.agitated_since = now
            return False
        if now - self.agitated_since >= self.hold_seconds and not self.played:
            self.played = True
            return True
        return False


class EmailAlertPersistence:
    def __init__(
        self,
        consecutive_required=EMAIL_CONSECUTIVE_AGITATED,
        cooldown_seconds=EMAIL_COOLDOWN_SECONDS,
    ):
        self.consecutive_required = consecutive_required
        self.cooldown_seconds = cooldown_seconds
        self.consecutive_agitated = 0
        self.last_sent_at = None

    def reset(self):
        self.consecutive_agitated = 0

    def update(self, level, now):
        if level != "AGITATED":
            self.consecutive_agitated = 0
            return False
        self.consecutive_agitated += 1
        if self.consecutive_agitated < self.consecutive_required:
            return False
        if (
            self.last_sent_at is not None
            and now - self.last_sent_at < self.cooldown_seconds
        ):
            return False
        self.last_sent_at = now
        self.consecutive_agitated = 0
        return True


class AudioAlertPlayer:
    def __init__(self, sound_path=ALERT_SOUND_PATH):
        self.sound_path = sound_path
        self._mci_open = False

    def play(self):
        if not os.path.isfile(self.sound_path):
            print(f"Alert sound not found: {self.sound_path}", file=sys.stderr)
            return

        ffplay = shutil.which("ffplay")
        if ffplay:
            try:
                subprocess.Popen(
                    [
                        ffplay,
                        "-nodisp",
                        "-autoexit",
                        "-loglevel",
                        "quiet",
                        self.sound_path,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                return
            except OSError as exc:
                print(
                    f"Could not start ffplay for the crowd alert: {exc}",
                    file=sys.stderr,
                )

        if os.name == "nt":
            winmm = ctypes.WinDLL("winmm")
            if not self._mci_open:
                quoted = self.sound_path.replace('"', "")
                open_cmd = f'open "{quoted}" type mpegvideo alias {_MCI_ALERT_ALIAS}'
                if winmm.mciSendStringW(open_cmd, None, 0, 0) != 0:
                    print("Could not open the crowd alert MP3.", file=sys.stderr)
                    return
                self._mci_open = True
            winmm.mciSendStringW(f"seek {_MCI_ALERT_ALIAS} to start", None, 0, 0)
            if winmm.mciSendStringW(f"play {_MCI_ALERT_ALIAS}", None, 0, 0) != 0:
                print("Could not play the crowd alert MP3.", file=sys.stderr)
            return

        print("MP3 alert playback requires ffplay on this platform.", file=sys.stderr)

    def close(self):
        if self._mci_open and os.name == "nt":
            ctypes.WinDLL("winmm").mciSendStringW(
                f"close {_MCI_ALERT_ALIAS}", None, 0, 0
            )
            self._mci_open = False

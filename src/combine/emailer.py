import os
import smtplib
import sys
import threading


class Mailer:
    """Sends email alerts over Gmail SMTP_SSL."""

    def __init__(self, sender=None, password=None, port=465):
        self.email = sender or os.environ.get("COMBINE_EMAIL_SEND", "")
        self.password = password or os.environ.get("COMBINE_EMAIL_PASSWORD", "")
        self.port = port

    def is_configured(self):
        return bool(self.email and self.password)

    def send(self, recipient, subject="ALERT!", body="AGITATED crowd detected!"):
        if not self.is_configured():
            raise ValueError(
                "Email credentials not configured. Set COMBINE_EMAIL_SEND and COMBINE_EMAIL_PASSWORD."
            )
        if not recipient:
            raise ValueError("Recipient email address is required.")

        message = f"Subject: {subject}\n\n{body}"
        with smtplib.SMTP_SSL("smtp.gmail.com", self.port) as server:
            server.login(self.email, self.password)
            server.sendmail(self.email, recipient, message)


def send_alert_async(recipient=None, subject="ALERT!", body="AGITATED crowd detected!"):
    """Send an email alert in a background thread so video playback does not stall."""
    target = recipient or os.environ.get("COMBINE_EMAIL_RECEIVE", "")
    mailer = Mailer()
    if not mailer.is_configured() or not target:
        print(
            "Alert email skipped: set COMBINE_EMAIL_SEND, COMBINE_EMAIL_PASSWORD, and COMBINE_EMAIL_RECEIVE.",
            file=sys.stderr,
        )
        return

    def _worker():
        try:
            mailer.send(target, subject=subject, body=body)
            print(f"Alert email sent to {target}.")
        except Exception as exc:
            print(f"Could not send alert email: {exc}", file=sys.stderr)

    threading.Thread(target=_worker, daemon=True).start()

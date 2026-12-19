import os
import smtplib
import sys
import threading
from email.message import EmailMessage


class Mailer:
    def __init__(self, sender=None, password=None, port=465, timeout=15):
        self.email = sender or os.environ.get("COMBINE_EMAIL_SEND", "")
        self.password = password or os.environ.get("COMBINE_EMAIL_PASSWORD", "")
        self.port = port
        self.timeout = timeout

    def is_configured(self):
        return bool(self.email and self.password)

    def send(self, recipient, subject="ALERT!", body="AGITATED crowd detected!"):
        if not self.is_configured():
            raise ValueError(
                "Email credentials not configured. Set COMBINE_EMAIL_SEND and COMBINE_EMAIL_PASSWORD."
            )
        if not recipient:
            raise ValueError("Recipient email address is required.")

        msg = EmailMessage()
        msg["From"] = self.email
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.set_content(body)

        with smtplib.SMTP_SSL(
            "smtp.gmail.com", self.port, timeout=self.timeout
        ) as server:
            server.login(self.email, self.password)
            server.send_message(msg)


def send_alert_async(recipient=None, subject="ALERT!", body="AGITATED crowd detected!"):
    target = recipient or os.environ.get("COMBINE_EMAIL_RECEIVE", "")
    mailer = Mailer()
    if not mailer.is_configured() or not target:
        print(
            "Alert email skipped: set COMBINE_EMAIL_SEND, "
            "COMBINE_EMAIL_PASSWORD, and COMBINE_EMAIL_RECEIVE.",
            file=sys.stderr,
        )
        return

    def _worker():
        try:
            mailer.send(target, subject=subject, body=body)
            print(f"Alert email sent to {target}.")
        except (smtplib.SMTPException, OSError, ValueError) as exc:
            print(f"Could not send alert email: {exc}", file=sys.stderr)

    threading.Thread(target=_worker, daemon=True).start()

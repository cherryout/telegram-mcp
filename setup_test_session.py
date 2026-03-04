#!/usr/bin/env python3
"""One-step setup for E2E tests. Creates .env with session string."""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

api_id = os.getenv("TELEGRAM_API_ID")
api_hash = os.getenv("TELEGRAM_API_HASH")

if not api_id or not api_hash:
    print("No API credentials found.")
    print("Go to https://my.telegram.org -> log in with phone -> 'API development tools'")
    print("Create any app name, copy api_id and api_hash.\n")
    api_id = input("API_ID: ").strip()
    api_hash = input("API_HASH: ").strip()
    if not api_id or not api_hash:
        print("Both API_ID and API_HASH are required.")
        sys.exit(1)

print("\nConnecting to Telegram...")
print("You will be asked for your phone number, verification code, and 2FA password.\n")

from telethon.sessions import StringSession
from telethon.sync import TelegramClient

with TelegramClient(StringSession(), int(api_id), api_hash) as client:
    session_string = StringSession.save(client.session)

with open(".env", "w") as f:
    f.write(f"TELEGRAM_API_ID={api_id}\n")
    f.write(f"TELEGRAM_API_HASH={api_hash}\n")
    f.write(f"TELEGRAM_SESSION_STRING={session_string}\n")

print("\n.env created! Now run:")
print("  uv run pytest test_acl_e2e.py -v")

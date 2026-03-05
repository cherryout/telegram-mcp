"""
Reproduces the Telethon StringSession entity resolution bug.

When using StringSession, bare positive integer IDs for channels fail
because Telethon assumes positive integers are PeerUser.
Channels need the -100 prefix (e.g., -1001269912188 instead of 1269912188).

After get_dialogs() populates the entity cache, bare integers work.
But StringSession loses the cache on process restart.
"""

import asyncio
import os

from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.sessions import StringSession

load_dotenv(override=True)

API_ID = int(os.getenv("TELEGRAM_API_ID"))
API_HASH = os.getenv("TELEGRAM_API_HASH")
SESSION_STRING = os.getenv("TELEGRAM_SESSION_STRING")


async def main():
    session = StringSession(SESSION_STRING)
    client = TelegramClient(session, API_ID, API_HASH)
    await client.connect()

    dialogs = await client.get_dialogs(limit=30)
    channel = None
    for d in dialogs:
        if getattr(d.entity, "broadcast", False):
            channel = d.entity
            break

    if not channel:
        print("No channel found in dialogs")
        await client.disconnect()
        return

    channel_id = channel.id
    channel_title = channel.title
    print(f"Target channel: {channel_title} (ID: {channel_id})")
    print()

    # Test 1: bare integer AFTER dialogs loaded — works (cache populated)
    print("=== Test 1: bare int AFTER get_dialogs() ===")
    try:
        entity = await client.get_entity(channel_id)
        msgs = await client.get_messages(entity, limit=1)
        print(f"  OK: got {len(msgs)} message(s)")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # Simulate MCP server restart — fresh StringSession, no cache
    await client.disconnect()
    fresh_session = StringSession(SESSION_STRING)
    client2 = TelegramClient(fresh_session, API_ID, API_HASH)
    await client2.connect()

    # Test 2: bare integer WITHOUT dialogs — fails
    print(f"\n=== Test 2: bare int {channel_id} WITHOUT get_dialogs() ===")
    try:
        entity = await client2.get_entity(channel_id)
        msgs = await client2.get_messages(entity, limit=1)
        print(f"  OK: got {len(msgs)} message(s)")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # Test 3: -100 prefixed ID — always works
    prefixed_id = int(f"-100{channel_id}")
    print(f"\n=== Test 3: prefixed int {prefixed_id} WITHOUT get_dialogs() ===")
    try:
        entity = await client2.get_entity(prefixed_id)
        msgs = await client2.get_messages(entity, limit=1)
        print(f"  OK: got {len(msgs)} message(s)")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # Test 4: username string — always works
    username = getattr(channel, "username", None)
    if username:
        print(f"\n=== Test 4: username @{username} WITHOUT get_dialogs() ===")
        try:
            entity = await client2.get_entity(f"@{username}")
            msgs = await client2.get_messages(entity, limit=1)
            print(f"  OK: got {len(msgs)} message(s)")
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")

    # Test 5: get_dialogs() then bare int — works again
    print(f"\n=== Test 5: bare int {channel_id} AFTER get_dialogs() ===")
    await client2.get_dialogs(limit=30)
    try:
        entity = await client2.get_entity(channel_id)
        msgs = await client2.get_messages(entity, limit=1)
        print(f"  OK: got {len(msgs)} message(s)")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    await client2.disconnect()
    print("\nConclusion: StringSession loses entity cache on restart.")
    print("Bare positive channel IDs only work if get_dialogs() was called first.")
    print("Fix: output channel IDs with -100 prefix, or always resolve via username.")


asyncio.run(main())

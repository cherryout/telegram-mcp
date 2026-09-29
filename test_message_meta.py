import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

os.environ["TELEGRAM_API_ID"] = "12345"
os.environ["TELEGRAM_API_HASH"] = "dummy_hash"

from telethon.tl.types import (
    MessageMediaDocument,
    MessageMediaPhoto,
    MessageMediaWebPage,
    MessageReplyHeader,
    PeerChannel,
    WebPageEmpty,
)

import main
from main import get_message_meta

CHAT_ID = -1001234567890
DATE = datetime(2026, 9, 29, 10, 0, tzinfo=timezone.utc)


def make_msg(msg_id=10, reply_to=None, sender_id=None, media=None, out=False, text="hi"):
    return SimpleNamespace(
        id=msg_id,
        date=DATE,
        message=text,
        sender=SimpleNamespace(first_name="Alice", last_name="Smith"),
        sender_id=sender_id,
        reply_to=reply_to,
        media=media,
        out=out,
        mentioned=False,
        views=None,
        forwards=None,
        reactions=None,
    )


def use_fake_client(monkeypatch, get_messages):
    monkeypatch.setattr(main, "ensure_connected", AsyncMock())
    monkeypatch.setattr(main, "resolve_entity", AsyncMock(return_value=object()))
    monkeypatch.setattr(main, "client", SimpleNamespace(get_messages=get_messages))


async def render_list_messages(monkeypatch, msg):
    use_fake_client(monkeypatch, AsyncMock(return_value=[msg]))
    line = await main.list_messages(CHAT_ID)
    print(line)
    return line


@pytest.mark.asyncio
async def test_plain_message_has_no_meta_segments(monkeypatch):
    line = await render_list_messages(monkeypatch, make_msg())
    assert line == f"ID: 10 | Alice Smith | Date: {DATE} | Message: hi"


@pytest.mark.asyncio
async def test_same_chat_reply(monkeypatch):
    msg = make_msg(sender_id=777, reply_to=MessageReplyHeader(reply_to_msg_id=5))
    line = await render_list_messages(monkeypatch, msg)
    assert line == f"ID: 10 | Alice Smith | Date: {DATE} | reply to 5 | sender_id: 777 | Message: hi"


@pytest.mark.asyncio
async def test_forum_plain_message_is_topic_not_reply(monkeypatch):
    msg = make_msg(sender_id=777, reply_to=MessageReplyHeader(reply_to_msg_id=3, forum_topic=True))
    line = await render_list_messages(monkeypatch, msg)
    assert line == f"ID: 10 | Alice Smith | Date: {DATE} | topic 3 | sender_id: 777 | Message: hi"
    assert "reply to" not in line


@pytest.mark.asyncio
async def test_forum_reply_has_topic_and_reply(monkeypatch):
    reply_to = MessageReplyHeader(reply_to_msg_id=8, reply_to_top_id=3, forum_topic=True)
    line = await render_list_messages(monkeypatch, make_msg(sender_id=777, reply_to=reply_to))
    assert line == (
        f"ID: 10 | Alice Smith | Date: {DATE} | reply to 8 | topic 3 | sender_id: 777 | Message: hi"
    )


@pytest.mark.asyncio
async def test_cross_chat_reply(monkeypatch):
    reply_to = MessageReplyHeader(reply_to_msg_id=42, reply_to_peer_id=PeerChannel(channel_id=555))
    line = await render_list_messages(monkeypatch, make_msg(sender_id=777, reply_to=reply_to))
    assert line == (
        f"ID: 10 | Alice Smith | Date: {DATE} | reply to 42 in chat -1000000000555"
        f" | sender_id: 777 | Message: hi"
    )


@pytest.mark.asyncio
async def test_media_message(monkeypatch):
    msg = make_msg(sender_id=777, media=MessageMediaPhoto(), text="")
    line = await render_list_messages(monkeypatch, msg)
    assert line == (
        f"ID: 10 | Alice Smith | Date: {DATE} | sender_id: 777 | media: photo"
        f" | Message: [Media/No text]"
    )


@pytest.mark.asyncio
async def test_outgoing_message_keeps_you_marker(monkeypatch):
    line = await render_list_messages(monkeypatch, make_msg(sender_id=777, out=True))
    assert line == (
        f"ID: 10 | Alice Smith | Date: {DATE} | sender_id: 777 | outgoing | @you | Message: hi"
    )


@pytest.mark.asyncio
async def test_sender_id_only(monkeypatch):
    line = await render_list_messages(monkeypatch, make_msg(sender_id=-1009876))
    assert line == f"ID: 10 | Alice Smith | Date: {DATE} | sender_id: -1009876 | Message: hi"


@pytest.mark.parametrize(
    "media, kind",
    [
        (MessageMediaPhoto(), "photo"),
        (MessageMediaDocument(), "document"),
        (MessageMediaWebPage(webpage=WebPageEmpty(id=1)), "webpage"),
    ],
)
def test_media_kind_strips_class_prefix(media, kind):
    assert get_message_meta(make_msg(media=media)) == f" | media: {kind}"


def test_cross_chat_forum_reply_keeps_topic():
    reply_to = MessageReplyHeader(
        reply_to_msg_id=42,
        reply_to_top_id=3,
        forum_topic=True,
        reply_to_peer_id=PeerChannel(channel_id=555),
    )
    assert get_message_meta(make_msg(reply_to=reply_to)) == (
        " | reply to 42 in chat -1000000000555 | topic 3"
    )


def test_reply_header_without_msg_id_is_ignored():
    assert get_message_meta(make_msg(reply_to=MessageReplyHeader())) == ""


@pytest.mark.asyncio
async def test_message_context_fetches_only_same_chat_replies(monkeypatch):
    forum_plain = make_msg(
        msg_id=10, sender_id=777, reply_to=MessageReplyHeader(reply_to_msg_id=3, forum_topic=True)
    )
    get_messages = AsyncMock(side_effect=[[], forum_plain, []])
    use_fake_client(monkeypatch, get_messages)

    result = await main.get_message_context(CHAT_ID, 10, context_size=1)

    assert f"ID: 10 | Alice Smith | {DATE} [THIS MESSAGE] | topic 3 | sender_id: 777\nhi" in result
    assert get_messages.await_count == 3


@pytest.mark.asyncio
async def test_message_context_fetches_same_chat_reply(monkeypatch):
    reply = make_msg(msg_id=10, sender_id=777, reply_to=MessageReplyHeader(reply_to_msg_id=5))
    replied = make_msg(msg_id=5, text="original")
    get_messages = AsyncMock(side_effect=[[], reply, [], replied])
    use_fake_client(monkeypatch, get_messages)

    result = await main.get_message_context(CHAT_ID, 10, context_size=1)

    assert (
        f"ID: 10 | Alice Smith | {DATE} [THIS MESSAGE] | reply to 5 | sender_id: 777"
        f"\n  → Replied message: [Alice] original\nhi"
    ) in result
    assert get_messages.await_args_list[-1].kwargs == {"ids": 5}

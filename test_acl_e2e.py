import os

from dotenv import load_dotenv

load_dotenv(override=True)

import pytest
import pytest_asyncio

_session = os.getenv("TELEGRAM_SESSION_STRING") or os.getenv("TELEGRAM_SESSION_NAME")
if not _session:
    pytest.skip("Requires real Telegram session", allow_module_level=True)

from acl import ChatRule, EntityTypeCache, Policy, install_acl
from main import client, mcp

pytestmark = pytest.mark.asyncio(loop_scope="module")


def _make_policy(**overrides):
    defaults = {
        "read_chats": None,
        "write_chats": None,
        "search_chats": None,
        "deny_types": frozenset(),
        "denied_tools": frozenset(),
        "max_history_depth": None,
        "mention_only": False,
    }
    defaults.update(overrides)
    return Policy(**defaults)


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def tg():
    await client.connect()
    if not await client.is_user_authorized():
        await client.disconnect()
        pytest.skip("Telegram session not authorized")

    me = await client.get_me()
    my_id = me.id

    dialogs = await client.get_dialogs(limit=10)
    other_id = None
    for d in dialogs:
        if d.entity.id != my_id:
            other_id = d.entity.id
            break

    if other_id is None:
        await client.disconnect()
        pytest.skip("Need at least one other chat besides Saved Messages")

    msg = await client.send_message("me", "[ACL E2E] seed message")

    yield {"my_id": my_id, "other_id": other_id, "msg_id": msg.id}

    messages = await client.get_messages("me", limit=30)
    to_delete = [m.id for m in messages if m.message and "[ACL E2E]" in m.message]
    if to_delete:
        await client.delete_messages("me", to_delete)
    await client.disconnect()


@pytest.fixture(autouse=True)
def save_restore_tools():
    tools = mcp._tool_manager._tools
    originals = {name: tool.fn for name, tool in tools.items()}
    yield
    for name, tool in tools.items():
        tool.fn = originals[name]


async def _call(name, args=None):
    return await mcp._tool_manager.call_tool(name, args or {})


class TestACLE2E:

    async def test_denied_tool_blocked(self, tg):
        policy = _make_policy(denied_tools=frozenset({"ban_user"}))
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("ban_user", {"chat_id": tg["my_id"], "user_id": tg["my_id"]})
        assert "Access denied" in result
        assert "ban_user" in result

    async def test_non_denied_tool_passes(self, tg):
        policy = _make_policy(denied_tools=frozenset({"ban_user"}))
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("send_message", {
            "chat_id": tg["my_id"], "message": "[ACL E2E] non-denied pass",
        })
        assert "Access denied" not in result
        assert "Message sent successfully" in result

    async def test_read_allowed(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            read_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("get_chat", {"chat_id": tg["my_id"]})
        assert "Access denied" not in result
        assert f"ID: {tg['my_id']}" in result

    async def test_read_denied(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            read_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("get_chat", {"chat_id": tg["other_id"]})
        assert "Access denied" in result

    async def test_write_allowed(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            write_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("send_message", {
            "chat_id": tg["my_id"], "message": "[ACL E2E] write allowed",
        })
        assert "Access denied" not in result
        assert "Message sent successfully" in result

    async def test_write_denied(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            write_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("send_message", {
            "chat_id": tg["other_id"], "message": "[ACL E2E] should not send",
        })
        assert "Access denied" in result

    async def test_deny_types_blocks(self, tg):
        policy = _make_policy(deny_types=frozenset({"user"}))
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("get_chat", {"chat_id": tg["my_id"]})
        assert "Access denied" in result
        assert "user" in result

    async def test_list_chats_filtering(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            read_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("list_chats", {})
        assert str(tg["my_id"]) in result
        assert str(tg["other_id"]) not in result

    async def test_forward_dual_chat_allowed(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            write_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("forward_message", {
            "from_chat_id": tg["my_id"],
            "message_id": tg["msg_id"],
            "to_chat_id": tg["my_id"],
        })
        assert "Access denied" not in result
        assert "forwarded" in result

    async def test_forward_denied_target(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            write_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("forward_message", {
            "from_chat_id": tg["my_id"],
            "message_id": tg["msg_id"],
            "to_chat_id": tg["other_id"],
        })
        assert "Access denied" in result

    async def test_search_uses_search_chats(self, tg):
        my = str(tg["my_id"])
        other = str(tg["other_id"])
        policy = _make_policy(
            search_chats=ChatRule(allow=frozenset({my}), deny=frozenset()),
            read_chats=ChatRule(allow=frozenset({other}), deny=frozenset()),
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        allowed = await _call("search_messages", {
            "chat_id": tg["my_id"], "query": "ACL E2E",
        })
        assert "Access denied" not in allowed

        denied = await _call("search_messages", {
            "chat_id": tg["other_id"], "query": "ACL E2E",
        })
        assert "Access denied" in denied

    async def test_global_tool_bypasses_acl(self, tg):
        my = str(tg["my_id"])
        policy = _make_policy(
            read_chats=ChatRule(allow=frozenset({my}), deny=frozenset())
        )
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("get_me")
        assert "Access denied" not in result
        assert str(tg["my_id"]) in result

    async def test_mention_only_shows_own_messages(self, tg):
        await client.send_message("me", "[ACL E2E] mention_only test")

        policy = _make_policy(mention_only=True)
        install_acl(mcp, policy, EntityTypeCache(client))

        result = await _call("get_messages", {"chat_id": tg["my_id"]})
        assert "@you" in result
        for line in result.split("\n"):
            if line.startswith("ID: "):
                assert "| @you |" in line

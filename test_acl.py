import json
import os
import tempfile
import time
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("TELEGRAM_API_ID", "12345")
os.environ.setdefault("TELEGRAM_API_HASH", "dummy_hash")

from acl import (
    ChatRule,
    EntityTypeCache,
    LIST_CHAT_BROAD_LIMIT,
    MENTION_FILTER_TOOLS,
    Policy,
    _broaden_list_chats_kwargs,
    _check_rule,
    _extract_chat_ids,
    _filter_list_chats_result,
    _filter_mention_only,
    _resolve_chat_id,
    _resolve_folder,
    _resolve_names,
    _inject_history_depth,
    _make_acl_wrapper,
    _normalize_type_from_display,
    _parse_duration,
    _trim_list_chats_result,
    _validate_config,
    install_acl,
    load_policy,
)


# --- Policy evaluation tests ---

class TestCheckRule:
    def test_none_rule_allows_all(self):
        assert _check_rule(None, "123") is True

    def test_allow_list_whitelist(self):
        rule = ChatRule(allow=frozenset({"100", "200"}), deny=frozenset())
        assert _check_rule(rule, "100") is True
        assert _check_rule(rule, "999") is False

    def test_deny_list_blacklist(self):
        rule = ChatRule(allow=frozenset(), deny=frozenset({"100"}))
        assert _check_rule(rule, "100") is False
        assert _check_rule(rule, "200") is True

    def test_allow_takes_precedence_over_deny(self):
        rule = ChatRule(allow=frozenset({"100"}), deny=frozenset({"200"}))
        assert _check_rule(rule, "100") is True
        assert _check_rule(rule, "200") is False

    def test_empty_rule_allows_all(self):
        rule = ChatRule(allow=frozenset(), deny=frozenset())
        assert _check_rule(rule, "anything") is True


# --- Duration parsing ---

class TestParseDuration:
    def test_days(self):
        assert _parse_duration("30d") == timedelta(days=30)

    def test_weeks(self):
        assert _parse_duration("2w") == timedelta(weeks=2)

    def test_months(self):
        assert _parse_duration("3m") == timedelta(days=90)

    def test_years(self):
        assert _parse_duration("1y") == timedelta(days=365)

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="Invalid duration"):
            _parse_duration("abc")

    def test_invalid_unit(self):
        with pytest.raises(ValueError, match="Invalid duration"):
            _parse_duration("10x")


# --- Config validation ---

class TestValidateConfig:
    def test_valid_config(self):
        config = {
            "chats": {"read": ["@chan1"], "deny_read": ["@chan2"], "deny_types": ["user"]},
            "tools": {"deny": ["ban_user"]},
            "history": {"max_depth": "30d"},
        }
        assert _validate_config(config, {"ban_user", "send_message"}) == []

    def test_empty_config(self):
        assert _validate_config({}) == []

    def test_read_deny_read_overlap(self):
        config = {"chats": {"read": ["@chan1"], "deny_read": ["@chan1"]}}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "both 'read' and 'deny_read'" in errors[0]

    def test_write_deny_write_overlap(self):
        config = {"chats": {"write": ["-100123"], "deny_write": ["-100123"]}}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "both 'write' and 'deny_write'" in errors[0]

    def test_invalid_deny_type(self):
        config = {"chats": {"deny_types": ["user", "supergroup"]}}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "Invalid deny_types" in errors[0]

    def test_unknown_denied_tool(self):
        config = {"tools": {"deny": ["nonexistent_tool"]}}
        errors = _validate_config(config, {"ban_user"})
        assert len(errors) == 1
        assert "Unknown tools" in errors[0]

    def test_invalid_max_depth(self):
        config = {"history": {"max_depth": "abc"}}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "Invalid max_depth" in errors[0]


# --- EntityTypeCache ---

class TestEntityTypeCache:
    @pytest.mark.asyncio
    async def test_cache_hit(self):
        mock_client = AsyncMock()
        mock_user = MagicMock(spec=["id"])
        mock_user.__class__ = type("User", (), {})
        mock_client.get_entity = AsyncMock(return_value=mock_user)

        from telethon.tl.types import User as TUser

        cache = EntityTypeCache(mock_client, ttl_seconds=60)
        real_user = MagicMock(spec=TUser)
        real_user.__class__ = TUser
        mock_client.get_entity = AsyncMock(return_value=real_user)

        result1 = await cache.get_type(123)
        result2 = await cache.get_type(123)
        assert result1 == "user"
        assert result2 == "user"
        assert mock_client.get_entity.call_count == 1

    @pytest.mark.asyncio
    async def test_cache_miss_after_ttl(self):
        from telethon.tl.types import User as TUser

        mock_client = AsyncMock()
        real_user = MagicMock(spec=TUser)
        real_user.__class__ = TUser
        mock_client.get_entity = AsyncMock(return_value=real_user)

        cache = EntityTypeCache(mock_client, ttl_seconds=0)
        await cache.get_type(123)
        await cache.get_type(123)
        assert mock_client.get_entity.call_count == 2

    @pytest.mark.asyncio
    async def test_resolution_failure(self):
        mock_client = AsyncMock()
        mock_client.get_entity = AsyncMock(side_effect=Exception("not found"))

        cache = EntityTypeCache(mock_client)
        result = await cache.get_type(999)
        assert result is None


# --- Wrapper tests ---

class TestACLWrapper:
    def _make_policy(self, **overrides):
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

    def _make_tool_obj(self, read_only=False):
        tool = MagicMock()
        annotations = MagicMock()
        annotations.readOnlyHint = read_only
        tool.annotations = annotations
        return tool

    @pytest.mark.asyncio
    async def test_denied_tool(self):
        policy = self._make_policy(denied_tools=frozenset({"ban_user"}))
        original = AsyncMock(return_value="ok")
        tool_obj = self._make_tool_obj()

        wrapper = _make_acl_wrapper(original, "ban_user", tool_obj, policy, MagicMock())
        result = await wrapper(chat_id="123")
        assert "Access denied" in result
        assert "ban_user" in result
        original.assert_not_called()

    @pytest.mark.asyncio
    async def test_global_tool_always_passes(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="contacts list")
        tool_obj = self._make_tool_obj(read_only=True)

        wrapper = _make_acl_wrapper(original, "list_contacts", tool_obj, policy, MagicMock())
        result = await wrapper()
        assert result == "contacts list"
        original.assert_called_once()

    @pytest.mark.asyncio
    async def test_read_allowed(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="messages")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "get_chat", tool_obj, policy, cache)
        result = await wrapper(chat_id="100")
        assert result == "messages"

    @pytest.mark.asyncio
    async def test_read_denied(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="messages")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "get_chat", tool_obj, policy, cache)
        result = await wrapper(chat_id="999")
        assert "Access denied" in result

    @pytest.mark.asyncio
    async def test_write_allowed(self):
        policy = self._make_policy(
            write_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="sent")
        tool_obj = self._make_tool_obj(read_only=False)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "send_message", tool_obj, policy, cache)
        result = await wrapper(chat_id="100")
        assert result == "sent"

    @pytest.mark.asyncio
    async def test_write_denied(self):
        policy = self._make_policy(
            write_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="sent")
        tool_obj = self._make_tool_obj(read_only=False)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "send_message", tool_obj, policy, cache)
        result = await wrapper(chat_id="999")
        assert "Access denied" in result

    @pytest.mark.asyncio
    async def test_deny_types_blocks(self):
        policy = self._make_policy(deny_types=frozenset({"user"}))
        original = AsyncMock(return_value="ok")
        tool_obj = self._make_tool_obj(read_only=True)

        cache = AsyncMock(spec=EntityTypeCache)
        cache.get_type = AsyncMock(return_value="user")

        wrapper = _make_acl_wrapper(original, "get_chat", tool_obj, policy, cache)
        result = await wrapper(chat_id="123")
        assert "Access denied" in result
        assert "user" in result

    @pytest.mark.asyncio
    async def test_forward_message_dual_chat(self):
        policy = self._make_policy(
            write_chats=ChatRule(allow=frozenset({"100", "200"}), deny=frozenset())
        )
        original = AsyncMock(return_value="forwarded")
        tool_obj = self._make_tool_obj(read_only=False)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "forward_message", tool_obj, policy, cache)
        result = await wrapper(from_chat_id="100", to_chat_id="200", message_id=1)
        assert result == "forwarded"

    @pytest.mark.asyncio
    async def test_forward_message_denied_target(self):
        policy = self._make_policy(
            write_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="forwarded")
        tool_obj = self._make_tool_obj(read_only=False)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "forward_message", tool_obj, policy, cache)
        result = await wrapper(from_chat_id="100", to_chat_id="999", message_id=1)
        assert "Access denied" in result

    @pytest.mark.asyncio
    async def test_search_uses_search_rule(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset()),
            search_chats=ChatRule(allow=frozenset({"200"}), deny=frozenset()),
        )
        original = AsyncMock(return_value="found")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "search_messages", tool_obj, policy, cache)
        result = await wrapper(chat_id="200", query="test")
        assert result == "found"

        result2 = await wrapper(chat_id="100", query="test")
        assert "Access denied" in result2

    @pytest.mark.asyncio
    async def test_search_falls_back_to_read(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset()),
        )
        original = AsyncMock(return_value="found")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "search_messages", tool_obj, policy, cache)
        result = await wrapper(chat_id="100", query="test")
        assert result == "found"

    @pytest.mark.asyncio
    async def test_no_chat_id_passes_through(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset())
        )
        original = AsyncMock(return_value="ok")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "some_tool", tool_obj, policy, cache)
        result = await wrapper(query="test")
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_history_depth_injection(self):
        depth = timedelta(days=30)
        policy = self._make_policy(max_history_depth=depth)
        original = AsyncMock(return_value="history")
        tool_obj = self._make_tool_obj(read_only=True)
        cache = MagicMock()

        wrapper = _make_acl_wrapper(original, "get_history", tool_obj, policy, cache)
        await wrapper(chat_id="100", limit=50)

        call_kwargs = original.call_args.kwargs
        assert "from_date" in call_kwargs


# --- Filter list_chats result ---

class TestFilterListChats:
    def test_no_policy_returns_unchanged(self):
        policy_no_rules = Policy(
            read_chats=None,
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        result = "Chat ID: 100, Title: Test, Type: User\nChat ID: 200, Title: Other, Type: Group"
        cache = MagicMock()
        assert _filter_list_chats_result(result, policy_no_rules, cache) == result

    def test_allow_list_filters(self):
        policy = Policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset()),
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        result = "Chat ID: 100, Title: Allowed, Type: User\nChat ID: 200, Title: Hidden, Type: Group"
        cache = MagicMock()
        filtered = _filter_list_chats_result(result, policy, cache)
        assert "100" in filtered
        assert "200" not in filtered

    def test_deny_types_filters(self):
        policy = Policy(
            read_chats=None,
            write_chats=None,
            search_chats=None,
            deny_types=frozenset({"channel"}),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        result = "Chat ID: 100, Title: Group, Type: Group\nChat ID: 200, Title: Chan, Type: Channel"
        cache = MagicMock()
        filtered = _filter_list_chats_result(result, policy, cache)
        assert "100" in filtered
        assert "200" not in filtered

    def test_empty_result(self):
        policy = Policy(
            read_chats=ChatRule(allow=frozenset({"999"}), deny=frozenset()),
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        result = "Chat ID: 100, Title: Test, Type: User"
        cache = MagicMock()
        filtered = _filter_list_chats_result(result, policy, cache)
        assert "No chats found" in filtered


# --- Broaden / trim list_chats kwargs ---

class TestBroadenListChatsKwargs:
    def _allow_policy(self):
        return Policy(
            read_chats=ChatRule(allow=frozenset({"100"}), deny=frozenset()),
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )

    def _no_rule_policy(self):
        return Policy(
            read_chats=None,
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )

    def test_no_allow_set_keeps_kwargs(self):
        kwargs = {"limit": 5}
        out, spec = _broaden_list_chats_kwargs("list_chats", kwargs, self._no_rule_policy())
        assert out == kwargs
        assert spec is None

    def test_list_chats_bumps_limit_and_records_spec(self):
        kwargs = {"limit": 5}
        out, spec = _broaden_list_chats_kwargs("list_chats", kwargs, self._allow_policy())
        assert out["limit"] == LIST_CHAT_BROAD_LIMIT
        assert spec == {"tool": "list_chats", "limit": 5}

    def test_list_chats_user_limit_above_broad_kept(self):
        kwargs = {"limit": LIST_CHAT_BROAD_LIMIT + 50}
        out, spec = _broaden_list_chats_kwargs("list_chats", kwargs, self._allow_policy())
        assert out["limit"] == LIST_CHAT_BROAD_LIMIT + 50
        assert spec["limit"] == LIST_CHAT_BROAD_LIMIT + 50

    def test_get_chats_bumps_page_size_and_records_spec(self):
        kwargs = {"page": 2, "page_size": 5}
        out, spec = _broaden_list_chats_kwargs("get_chats", kwargs, self._allow_policy())
        assert out["page"] == 1
        assert out["page_size"] == LIST_CHAT_BROAD_LIMIT
        assert spec == {"tool": "get_chats", "page": 2, "page_size": 5}


class TestTrimListChatsResult:
    def test_no_chats_passthrough(self):
        assert _trim_list_chats_result(
            "No chats found matching the criteria.",
            {"tool": "list_chats", "limit": 5},
        ) == "No chats found matching the criteria."

    def test_list_chats_trims_to_limit(self):
        result = "\n".join(f"Chat ID: {i}, Title: T{i}, Type: User" for i in range(10))
        trimmed = _trim_list_chats_result(result, {"tool": "list_chats", "limit": 3})
        assert trimmed.count("Chat ID:") == 3
        assert "Chat ID: 0" in trimmed
        assert "Chat ID: 9" not in trimmed

    def test_get_chats_pages(self):
        result = "\n".join(f"Chat ID: {i}, Title: T{i}, Type: User" for i in range(25))
        trimmed = _trim_list_chats_result(
            result,
            {"tool": "get_chats", "page": 2, "page_size": 10},
        )
        assert trimmed.count("Chat ID:") == 10
        assert "Chat ID: 10" in trimmed
        assert "Chat ID: 9" not in trimmed
        assert "Chat ID: 20" not in trimmed

    def test_get_chats_page_out_of_range(self):
        result = "Chat ID: 1, Title: A, Type: User"
        trimmed = _trim_list_chats_result(
            result,
            {"tool": "get_chats", "page": 5, "page_size": 10},
        )
        assert trimmed == "Page out of range."


class TestListChatsWrapperIntegration:
    @pytest.mark.asyncio
    async def test_wrapper_broadens_and_trims(self):
        policy = Policy(
            read_chats=ChatRule(allow=frozenset({"100", "300"}), deny=frozenset()),
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        captured_limits = []

        async def fake_list_chats(**kwargs):
            captured_limits.append(kwargs.get("limit"))
            lines = [
                "Chat ID: 999, Title: Other, Type: User",
                "Chat ID: 888, Title: Other, Type: User",
                "Chat ID: 100, Title: Allowed1, Type: User",
                "Chat ID: 777, Title: Other, Type: User",
                "Chat ID: 300, Title: Allowed2, Type: User",
            ]
            return "\n".join(lines[: kwargs.get("limit", 20)])

        tool_obj = MagicMock()
        tool_obj.annotations.readOnlyHint = True
        wrapper = _make_acl_wrapper(
            fake_list_chats, "list_chats", tool_obj, policy, MagicMock()
        )

        result = await wrapper(limit=2)
        assert captured_limits == [LIST_CHAT_BROAD_LIMIT]
        assert "Chat ID: 100" in result
        assert "Chat ID: 300" in result
        assert "Chat ID: 999" not in result
        assert result.count("Chat ID:") == 2


# --- Normalize type ---

class TestNormalizeType:
    def test_user(self):
        assert _normalize_type_from_display("User") == "user"

    def test_group(self):
        assert _normalize_type_from_display("Group") == "group"

    def test_group_basic(self):
        assert _normalize_type_from_display("Group (Basic)") == "group"

    def test_supergroup(self):
        assert _normalize_type_from_display("Supergroup") == "group"

    def test_channel(self):
        assert _normalize_type_from_display("Channel") == "channel"


# --- Extract chat ids ---

class TestExtractChatIds:
    def test_regular_chat_id(self):
        assert _extract_chat_ids("get_chat", {"chat_id": "123"}) == ["123"]

    def test_group_id(self):
        assert _extract_chat_ids("promote_admin", {"group_id": "456"}) == ["456"]

    def test_forward_message(self):
        ids = _extract_chat_ids("forward_message", {"from_chat_id": "100", "to_chat_id": "200"})
        assert ids == ["100", "200"]

    def test_no_chat_id(self):
        assert _extract_chat_ids("get_me", {}) == []


# --- Inject history depth ---

class TestInjectHistoryDepth:
    def test_injects_from_date(self):
        kwargs = {"chat_id": "123", "limit": 50}
        result = _inject_history_depth(kwargs, timedelta(days=30))
        assert "from_date" in result
        assert kwargs.get("from_date") is None  # original not mutated

    def test_does_not_override_existing_from_date(self):
        kwargs = {"chat_id": "123", "from_date": "2024-01-01"}
        result = _inject_history_depth(kwargs, timedelta(days=30))
        assert result["from_date"] == "2024-01-01"


# --- load_policy ---

class TestLoadPolicy:
    @pytest.mark.asyncio
    async def test_load_valid_config(self):
        config = {
            "chats": {"read": ["-100123"]},
            "history": {"max_depth": "7d"},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()

            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is not None
        assert policy.read_chats is not None
        assert str(-100123) in policy.read_chats.allow
        assert policy.max_history_depth == timedelta(days=7)

    @pytest.mark.asyncio
    async def test_load_invalid_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not json")
            f.flush()

            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is None

    @pytest.mark.asyncio
    async def test_load_nonexistent_file(self):
        mock_client = AsyncMock()
        policy = await load_policy("/nonexistent/path.json", mock_client)
        assert policy is None

    @pytest.mark.asyncio
    async def test_load_with_validation_error(self):
        config = {"chats": {"read": ["@chan"], "deny_read": ["@chan"]}}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()

            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is None

    @pytest.mark.asyncio
    async def test_load_empty_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            f.flush()

            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is not None
        assert policy.read_chats is None
        assert policy.write_chats is None
        assert policy.denied_tools == frozenset()

    @pytest.mark.asyncio
    async def test_username_resolution(self):
        config = {"chats": {"read": ["@test_channel"]}}

        mock_entity = MagicMock()
        mock_entity.id = 999
        mock_client = AsyncMock()
        mock_client.get_entity = AsyncMock(return_value=mock_entity)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()

            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is not None
        assert "999" in policy.read_chats.allow


# --- install_acl ---

class TestInstallACL:
    def test_wraps_all_tools(self):
        mock_tool1 = MagicMock()
        mock_tool1.fn = AsyncMock()
        mock_tool1.annotations = MagicMock()
        mock_tool1.annotations.readOnlyHint = True

        mock_tool2 = MagicMock()
        mock_tool2.fn = AsyncMock()
        mock_tool2.annotations = MagicMock()
        mock_tool2.annotations.readOnlyHint = False

        mock_server = MagicMock()
        mock_server._tool_manager._tools = {"tool1": mock_tool1, "tool2": mock_tool2}

        policy = Policy(
            read_chats=None,
            write_chats=None,
            search_chats=None,
            deny_types=frozenset(),
            denied_tools=frozenset(),
            max_history_depth=None,
            mention_only=False,
        )
        cache = MagicMock()

        original_fn1 = mock_tool1.fn
        original_fn2 = mock_tool2.fn
        install_acl(mock_server, policy, cache)

        assert mock_tool1.fn is not original_fn1
        assert mock_tool2.fn is not original_fn2


# --- Filter mention_only ---

class TestFilterMentionOnly:
    def test_keeps_mentioned_lines(self):
        result = (
            "ID: 1 | Alice | Date: 2024-01-01 | @you | Message: hello\n"
            "ID: 2 | Bob | Date: 2024-01-01 | Message: world"
        )
        filtered = _filter_mention_only(result)
        assert "ID: 1" in filtered
        assert "ID: 2" not in filtered

    def test_keeps_own_messages(self):
        result = "ID: 5 | You | Date: 2024-01-01 | @you | Message: my msg"
        filtered = _filter_mention_only(result)
        assert "ID: 5" in filtered

    def test_empty_input(self):
        assert _filter_mention_only("") == ""

    def test_no_match_returns_fallback(self):
        result = "ID: 1 | Bob | Date: 2024-01-01 | Message: hi"
        filtered = _filter_mention_only(result)
        assert "No messages matching mention filter" in filtered

    def test_non_message_lines_pass_through(self):
        result = "Page 1 of 3\nID: 1 | Bob | Date: 2024-01-01 | Message: hi"
        filtered = _filter_mention_only(result)
        assert "Page 1 of 3" in filtered

    def test_at_you_in_body_ignored(self):
        result = "ID: 1 | Bob | Date: 2024-01-01 | Message: hey @you check this"
        filtered = _filter_mention_only(result)
        assert "ID: 1" not in filtered

    def test_with_reply_info(self):
        result = "ID: 3 | Alice | Date: 2024-01-01 | reply to 1 | @you | Message: reply"
        filtered = _filter_mention_only(result)
        assert "ID: 3" in filtered

    def test_multiline_kept_message(self):
        result = (
            "ID: 1 | Alice | Date: 2024-01-01 | @you | Message: hello\n"
            "second line of message\n"
            "third line"
        )
        filtered = _filter_mention_only(result)
        assert "ID: 1" in filtered
        assert "second line" in filtered
        assert "third line" in filtered

    def test_multiline_skipped_message(self):
        result = (
            "ID: 1 | Bob | Date: 2024-01-01 | Message: hello\n"
            "second line of message\n"
            "third line"
        )
        filtered = _filter_mention_only(result)
        assert "second line" not in filtered
        assert "third line" not in filtered

    def test_multiline_mixed(self):
        result = (
            "ID: 1 | Bob | Date: 2024-01-01 | Message: skip this\n"
            "skip continuation\n"
            "ID: 2 | Alice | Date: 2024-01-01 | @you | Message: keep this\n"
            "keep continuation\n"
            "ID: 3 | Eve | Date: 2024-01-01 | Message: skip too\n"
            "skip this too"
        )
        filtered = _filter_mention_only(result)
        assert "ID: 1" not in filtered
        assert "skip continuation" not in filtered
        assert "ID: 2" in filtered
        assert "keep continuation" in filtered
        assert "ID: 3" not in filtered
        assert "skip this too" not in filtered


# --- ACL wrapper with mention_only ---

class TestACLWrapperMentionOnly:
    def _make_policy(self, **overrides):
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

    def _make_tool_obj(self, read_only=True):
        tool = MagicMock()
        annotations = MagicMock()
        annotations.readOnlyHint = read_only
        tool.annotations = annotations
        return tool

    @pytest.mark.asyncio
    async def test_filters_get_history(self):
        policy = self._make_policy(mention_only=True)
        raw = (
            "ID: 1 | Alice | Date: 2024-01-01 | @you | Message: mentioned\n"
            "ID: 2 | Bob | Date: 2024-01-01 | Message: not mentioned"
        )
        original = AsyncMock(return_value=raw)
        tool_obj = self._make_tool_obj()
        wrapper = _make_acl_wrapper(original, "get_history", tool_obj, policy, MagicMock())
        result = await wrapper(chat_id="100")
        assert "ID: 1" in result
        assert "ID: 2" not in result

    @pytest.mark.asyncio
    async def test_filters_search_messages(self):
        policy = self._make_policy(mention_only=True)
        raw = "ID: 10 | Me | Date: 2024-01-01 | @you | Message: found"
        original = AsyncMock(return_value=raw)
        tool_obj = self._make_tool_obj()
        wrapper = _make_acl_wrapper(original, "search_messages", tool_obj, policy, MagicMock())
        result = await wrapper(chat_id="100", query="test")
        assert "ID: 10" in result

    @pytest.mark.asyncio
    async def test_filters_get_pinned_messages(self):
        policy = self._make_policy(mention_only=True)
        raw = "ID: 7 | Admin | Date: 2024-01-01 | Message: pinned note"
        original = AsyncMock(return_value=raw)
        tool_obj = self._make_tool_obj()
        wrapper = _make_acl_wrapper(original, "get_pinned_messages", tool_obj, policy, MagicMock())
        result = await wrapper(chat_id="100")
        assert "No messages matching mention filter" in result

    @pytest.mark.asyncio
    async def test_no_filter_when_disabled(self):
        policy = self._make_policy(mention_only=False)
        raw = "ID: 1 | Bob | Date: 2024-01-01 | Message: normal"
        original = AsyncMock(return_value=raw)
        tool_obj = self._make_tool_obj()
        wrapper = _make_acl_wrapper(original, "get_history", tool_obj, policy, MagicMock())
        result = await wrapper(chat_id="100")
        assert result == raw


# --- Validation and load_policy for mention_only ---

class TestMentionOnlyValidation:
    def test_valid_bool_true(self):
        config = {"mention_only": True}
        assert _validate_config(config) == []

    def test_valid_bool_false(self):
        config = {"mention_only": False}
        assert _validate_config(config) == []

    def test_invalid_string(self):
        config = {"mention_only": "yes"}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "mention_only" in errors[0]

    def test_invalid_int(self):
        config = {"mention_only": 1}
        errors = _validate_config(config)
        assert len(errors) == 1
        assert "mention_only" in errors[0]


class TestLoadPolicyMentionOnly:
    @pytest.mark.asyncio
    async def test_loads_mention_only_true(self):
        config = {"mention_only": True}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()
            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)
        os.unlink(f.name)
        assert policy is not None
        assert policy.mention_only is True

    @pytest.mark.asyncio
    async def test_defaults_to_false(self):
        config = {}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()
            mock_client = AsyncMock()
            policy = await load_policy(f.name, mock_client)
        os.unlink(f.name)
        assert policy is not None
        assert policy.mention_only is False

# --- Name resolution ---

class TestResolveNames:
    @pytest.mark.asyncio
    async def test_resolves_chat_title(self):
        dialog = MagicMock()
        dialog.entity.title = "My Channel"
        dialog.entity.first_name = None
        dialog.entity.last_name = None
        dialog.entity.id = 100

        mock_client = MagicMock()
        mock_client.iter_dialogs = MagicMock(return_value=AsyncIterator([dialog]))

        result = await _resolve_names(["My Channel"], mock_client)
        assert "100" in result

    @pytest.mark.asyncio
    async def test_resolves_user_full_name(self):
        dialog = MagicMock()
        dialog.entity.title = None
        dialog.entity.first_name = "John"
        dialog.entity.last_name = "Doe"
        dialog.entity.id = 200

        mock_client = MagicMock()
        mock_client.iter_dialogs = MagicMock(return_value=AsyncIterator([dialog]))

        result = await _resolve_names(["John Doe"], mock_client)
        assert "200" in result

    @pytest.mark.asyncio
    async def test_case_insensitive(self):
        dialog = MagicMock()
        dialog.entity.title = "Chelsea FC"
        dialog.entity.first_name = None
        dialog.entity.last_name = None
        dialog.entity.id = 300

        mock_client = MagicMock()
        mock_client.iter_dialogs = MagicMock(return_value=AsyncIterator([dialog]))

        result = await _resolve_names(["chelsea fc"], mock_client)
        assert "300" in result

    @pytest.mark.asyncio
    async def test_unresolved_name_skipped(self):
        mock_client = MagicMock()
        mock_client.iter_dialogs = MagicMock(return_value=AsyncIterator([]))

        result = await _resolve_names(["Nonexistent Chat"], mock_client)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_load_policy_with_chat_name(self):
        config = {"chats": {"deny_read": ["My Group"]}}

        mock_entity = MagicMock()
        mock_entity.id = 500
        mock_client = AsyncMock()
        mock_client.get_entity = AsyncMock(side_effect=Exception("not found"))

        dialog = MagicMock()
        dialog.entity.title = "My Group"
        dialog.entity.first_name = None
        dialog.entity.last_name = None
        dialog.entity.id = 500

        mock_client.iter_dialogs = MagicMock(return_value=AsyncIterator([dialog]))

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()
            policy = await load_policy(f.name, mock_client)

        os.unlink(f.name)
        assert policy is not None
        assert "500" in policy.read_chats.deny


class TestResolveFolder:
    @pytest.mark.asyncio
    async def test_resolves_folder_chats(self):
        from telethon.tl.types import DialogFilter, InputPeerUser, InputPeerChannel, InputPeerChat

        folder = MagicMock(spec=DialogFilter)
        folder.__class__ = DialogFilter
        folder.title = "Work"
        folder.include_peers = [
            InputPeerUser(user_id=100, access_hash=0),
            InputPeerChannel(channel_id=200, access_hash=0),
            InputPeerChat(chat_id=300),
        ]

        mock_result = MagicMock()
        mock_result.filters = [folder]

        mock_client = AsyncMock()
        mock_client.return_value = mock_result

        result = await _resolve_folder("Work", mock_client)
        assert "100" in result
        assert "200" in result
        assert "300" in result

    @pytest.mark.asyncio
    async def test_folder_not_found(self):
        from telethon.tl.types import DialogFilter

        mock_result = MagicMock()
        mock_result.filters = []

        mock_client = AsyncMock()
        mock_client.return_value = mock_result

        result = await _resolve_folder("Nonexistent", mock_client)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_case_insensitive(self):
        from telethon.tl.types import DialogFilter, InputPeerUser

        folder = MagicMock(spec=DialogFilter)
        folder.__class__ = DialogFilter
        folder.title = "My Folder"
        folder.include_peers = [InputPeerUser(user_id=100, access_hash=0)]

        mock_result = MagicMock()
        mock_result.filters = [folder]

        mock_client = AsyncMock()
        mock_client.return_value = mock_result

        result = await _resolve_folder("my folder", mock_client)
        assert "100" in result

    @pytest.mark.asyncio
    async def test_resolve_ids_with_folder_prefix(self):
        from telethon.tl.types import DialogFilter, InputPeerUser

        folder = MagicMock(spec=DialogFilter)
        folder.__class__ = DialogFilter
        folder.title = "Test"
        folder.include_peers = [InputPeerUser(user_id=100, access_hash=0)]

        mock_result = MagicMock()
        mock_result.filters = [folder]

        mock_client = AsyncMock()
        mock_client.return_value = mock_result
        mock_client.get_entity = AsyncMock(side_effect=Exception("not found"))

        from acl import _resolve_ids
        result = await _resolve_ids(["folder:Test", "999"], mock_client)
        assert "100" in result
        assert "999" in result



class TestResolveChatId:
    @pytest.mark.asyncio
    async def test_numeric_id_returns_as_is(self):
        cache = MagicMock(spec=EntityTypeCache)
        result = await _resolve_chat_id("123", cache)
        assert result == "123"

    @pytest.mark.asyncio
    async def test_negative_numeric_id_returns_as_is(self):
        cache = MagicMock(spec=EntityTypeCache)
        result = await _resolve_chat_id("-100123", cache)
        assert result == "-100123"

    @pytest.mark.asyncio
    async def test_username_resolved_to_id(self):
        mock_entity = MagicMock()
        mock_entity.id = 42
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(return_value=mock_entity)

        result = await _resolve_chat_id("@someuser", cache)
        assert result == "42"

    @pytest.mark.asyncio
    async def test_username_resolution_failure_returns_original(self):
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(side_effect=Exception("not found"))

        result = await _resolve_chat_id("@unknown", cache)
        assert result == "@unknown"


class TestACLWrapperUsernameResolution:
    def _make_policy(self, **overrides):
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

    def _make_tool_obj(self, read_only=True):
        tool = MagicMock()
        annotations = MagicMock()
        annotations.readOnlyHint = read_only
        tool.annotations = annotations
        return tool

    @pytest.mark.asyncio
    async def test_username_chat_id_resolved_for_read(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"42"}), deny=frozenset())
        )
        original = AsyncMock(return_value="messages")
        tool_obj = self._make_tool_obj(read_only=True)

        mock_entity = MagicMock()
        mock_entity.id = 42
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(return_value=mock_entity)

        wrapper = _make_acl_wrapper(original, "get_chat", tool_obj, policy, cache)
        result = await wrapper(chat_id="@someuser")
        assert result == "messages"

    @pytest.mark.asyncio
    async def test_username_chat_id_denied_when_not_in_allow(self):
        policy = self._make_policy(
            read_chats=ChatRule(allow=frozenset({"999"}), deny=frozenset())
        )
        original = AsyncMock(return_value="messages")
        tool_obj = self._make_tool_obj(read_only=True)

        mock_entity = MagicMock()
        mock_entity.id = 42
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(return_value=mock_entity)

        wrapper = _make_acl_wrapper(original, "get_chat", tool_obj, policy, cache)
        result = await wrapper(chat_id="@someuser")
        assert "Access denied" in result

    @pytest.mark.asyncio
    async def test_username_resolved_for_search(self):
        policy = self._make_policy(
            search_chats=ChatRule(allow=frozenset({"42"}), deny=frozenset())
        )
        original = AsyncMock(return_value="found")
        tool_obj = self._make_tool_obj(read_only=True)

        mock_entity = MagicMock()
        mock_entity.id = 42
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(return_value=mock_entity)

        wrapper = _make_acl_wrapper(original, "search_messages", tool_obj, policy, cache)
        result = await wrapper(chat_id="@someuser", query="test")
        assert result == "found"

    @pytest.mark.asyncio
    async def test_username_resolved_for_write(self):
        policy = self._make_policy(
            write_chats=ChatRule(allow=frozenset({"42"}), deny=frozenset())
        )
        original = AsyncMock(return_value="sent")
        tool_obj = self._make_tool_obj(read_only=False)

        mock_entity = MagicMock()
        mock_entity.id = 42
        cache = MagicMock(spec=EntityTypeCache)
        cache._client = AsyncMock()
        cache._client.get_entity = AsyncMock(return_value=mock_entity)

        wrapper = _make_acl_wrapper(original, "send_message", tool_obj, policy, cache)
        result = await wrapper(chat_id="@someuser")
        assert result == "sent"


class AsyncIterator:
    def __init__(self, items):
        self._items = items
        self._index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item


import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from telethon.tl.types import Channel, Chat, User

logger = logging.getLogger("telegram_mcp")

VALID_ENTITY_TYPES = frozenset({"user", "group", "channel"})
DURATION_PATTERN = re.compile(r"^(\d+)([dwmy])$")

CHAT_ID_PARAMS = ("chat_id", "group_id", "contact_id")
DUAL_CHAT_TOOLS = {
    "forward_message": ("from_chat_id", "to_chat_id"),
}
LIST_CHAT_TOOLS = frozenset({"list_chats", "get_chats"})
LIST_CHAT_BROAD_LIMIT = 1000
SEARCH_TOOLS = frozenset({"search_messages"})
HISTORY_TOOLS = frozenset({"get_history", "get_messages", "list_messages"})
MENTION_FILTER_TOOLS = frozenset({
    "get_history", "get_messages", "list_messages",
    "search_messages", "get_pinned_messages",
})
GLOBAL_TOOLS = frozenset({
    "get_me", "list_contacts", "search_contacts", "get_contact_ids",
    "export_contacts", "import_contacts", "get_blocked_users",
    "update_profile", "set_profile_photo", "delete_profile_photo",
    "get_privacy_settings", "set_privacy_settings",
    "get_sticker_sets", "get_gif_search", "get_bot_info",
    "set_bot_commands", "get_drafts", "list_folders", "get_folder",
    "create_folder", "delete_folder", "reorder_folders",
    "search_public_chats", "resolve_username",
})


@dataclass(frozen=True)
class ChatRule:
    allow: frozenset
    deny: frozenset


@dataclass(frozen=True)
class Policy:
    read_chats: Optional[ChatRule]
    write_chats: Optional[ChatRule]
    search_chats: Optional[ChatRule]
    deny_types: frozenset
    denied_tools: frozenset
    max_history_depth: Optional[timedelta]
    mention_only: bool = False


def _get_entity_filter_type(entity: Any) -> Optional[str]:
    if isinstance(entity, User):
        return "user"
    if isinstance(entity, Chat):
        return "group"
    if isinstance(entity, Channel):
        if getattr(entity, "megagroup", False):
            return "group"
        return "channel" if getattr(entity, "broadcast", False) else "group"
    return None


class EntityTypeCache:
    def __init__(self, tg_client: Any, ttl_seconds: int = 3600):
        self._client = tg_client
        self._ttl = ttl_seconds
        self._cache: dict[str, tuple[str, float]] = {}

    async def get_type(self, chat_id: Any) -> Optional[str]:
        key = str(chat_id)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and (now - cached[1]) < self._ttl:
            return cached[0]

        try:
            entity = await self._client.get_entity(chat_id)
            entity_type = _get_entity_filter_type(entity)
            if entity_type:
                self._cache[key] = (entity_type, now)
            return entity_type
        except ValueError:
            try:
                numeric = int(chat_id)
            except (ValueError, TypeError):
                numeric = None
            if numeric is not None and numeric > 0:
                try:
                    entity = await self._client.get_entity(int(f"-100{numeric}"))
                    entity_type = _get_entity_filter_type(entity)
                    if entity_type:
                        self._cache[key] = (entity_type, now)
                    return entity_type
                except Exception:
                    pass
            logger.warning("ACL: failed to resolve entity type for %s", chat_id)
            return None
        except Exception:
            logger.warning("ACL: failed to resolve entity type for %s", chat_id)
            return None


def _parse_duration(value: str) -> timedelta:
    match = DURATION_PATTERN.match(value)
    if not match:
        raise ValueError(f"Invalid duration format: {value!r}. Expected Nd, Nw, Nm, or Ny")
    amount = int(match.group(1))
    unit = match.group(2)
    if unit == "d":
        return timedelta(days=amount)
    if unit == "w":
        return timedelta(weeks=amount)
    if unit == "m":
        return timedelta(days=amount * 30)
    return timedelta(days=amount * 365)


def _check_rule(rule: Optional[ChatRule], chat_id: str) -> bool:
    if rule is None:
        return True
    cid = str(chat_id)
    if rule.allow:
        return cid in rule.allow
    if rule.deny:
        return cid not in rule.deny
    return True


async def _resolve_ids(refs: list[str], tg_client: Any) -> frozenset:
    resolved = set()
    name_refs = []
    for ref in refs:
        if ref.startswith("folder:"):
            folder_name = ref[7:]
            folder_ids = await _resolve_folder(folder_name, tg_client)
            resolved.update(folder_ids)
            continue
        try:
            numeric = int(ref)
            resolved.add(str(numeric))
        except (ValueError, TypeError):
            try:
                entity = await tg_client.get_entity(ref)
                resolved.add(str(entity.id))
            except Exception:
                name_refs.append(ref)

    if name_refs:
        resolved = resolved | await _resolve_names(name_refs, tg_client)

    return frozenset(resolved)


async def _resolve_folder(folder_name: str, tg_client: Any) -> set:
    from telethon.tl import functions
    from telethon.tl.types import DialogFilter, InputPeerChannel, InputPeerChat, InputPeerUser

    resolved = set()
    try:
        result = await tg_client(functions.messages.GetDialogFiltersRequest())
        target = None
        for f in result.filters if hasattr(result, "filters") else result:
            if not isinstance(f, DialogFilter):
                continue
            title = f.title
            if hasattr(title, "text"):
                title = title.text
            if str(title).lower() == folder_name.lower():
                target = f
                break

        if not target:
            logger.warning("ACL: folder %r not found", folder_name)
            return resolved

        for peer in getattr(target, "include_peers", []):
            if isinstance(peer, InputPeerUser):
                resolved.add(str(peer.user_id))
            elif isinstance(peer, InputPeerChat):
                resolved.add(str(peer.chat_id))
                resolved.add(str(-peer.chat_id))
            elif isinstance(peer, InputPeerChannel):
                resolved.add(str(peer.channel_id))
                resolved.add(f"-100{peer.channel_id}")

        logger.info("ACL: folder %r resolved to %d chats", folder_name, len(resolved))
    except Exception:
        logger.warning("ACL: failed to resolve folder %r", folder_name)

    return resolved


async def _resolve_names(names: list[str], tg_client: Any) -> set:
    resolved = set()
    remaining = set(n.lower() for n in names)
    try:
        async for dialog in tg_client.iter_dialogs():
            title = getattr(dialog.entity, "title", None) or ""
            name_parts = [
                getattr(dialog.entity, "first_name", None) or "",
                getattr(dialog.entity, "last_name", None) or "",
            ]
            full_name = " ".join(p for p in name_parts if p).strip()
            for candidate in (title, full_name):
                if candidate and candidate.lower() in remaining:
                    resolved.add(str(dialog.entity.id))
                    remaining.discard(candidate.lower())
            if not remaining:
                break
    except Exception:
        logger.warning("ACL: failed to iterate dialogs for name resolution")

    for name in remaining:
        logger.warning("ACL: could not resolve chat name %r, skipping", name)

    return resolved


def _validate_config(config: dict, registered_tools: Optional[set] = None) -> list[str]:
    errors = []
    chats = config.get("chats", {})

    read_set = set(chats.get("read", []))
    deny_read_set = set(chats.get("deny_read", []))
    overlap = read_set & deny_read_set
    if overlap:
        errors.append(f"Chat(s) in both 'read' and 'deny_read': {overlap}")

    write_set = set(chats.get("write", []))
    deny_write_set = set(chats.get("deny_write", []))
    overlap = write_set & deny_write_set
    if overlap:
        errors.append(f"Chat(s) in both 'write' and 'deny_write': {overlap}")

    deny_types = set(chats.get("deny_types", []))
    invalid_types = deny_types - VALID_ENTITY_TYPES
    if invalid_types:
        errors.append(f"Invalid deny_types: {invalid_types}. Valid: {VALID_ENTITY_TYPES}")

    tools_cfg = config.get("tools", {})
    denied_tools = set(tools_cfg.get("deny", []))
    if registered_tools and denied_tools:
        unknown = denied_tools - registered_tools
        if unknown:
            errors.append(f"Unknown tools in deny list: {unknown}")

    history = config.get("history", {})
    max_depth = history.get("max_depth")
    if max_depth and not DURATION_PATTERN.match(max_depth):
        errors.append(f"Invalid max_depth format: {max_depth!r}. Expected Nd, Nw, Nm, or Ny")

    mention_only = config.get("mention_only")
    if mention_only is not None and not isinstance(mention_only, bool):
        errors.append(f"'mention_only' must be a boolean, got {type(mention_only).__name__}")

    return errors


async def load_policy(
    config_path: str,
    tg_client: Any,
    registered_tools: Optional[set] = None,
) -> Optional[Policy]:
    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.error("ACL: failed to load config from %s: %s", config_path, e)
        return None

    errors = _validate_config(config, registered_tools)
    if errors:
        for err in errors:
            logger.error("ACL config error: %s", err)
        return None

    chats = config.get("chats", {})

    read_allow = await _resolve_ids(chats.get("read", []), tg_client)
    read_deny = await _resolve_ids(chats.get("deny_read", []), tg_client)
    read_rule = ChatRule(allow=read_allow, deny=read_deny) if read_allow or read_deny else None

    write_allow = await _resolve_ids(chats.get("write", []), tg_client)
    write_deny = await _resolve_ids(chats.get("deny_write", []), tg_client)
    write_rule = ChatRule(allow=write_allow, deny=write_deny) if write_allow or write_deny else None

    search_refs = chats.get("search", [])
    if search_refs:
        search_allow = await _resolve_ids(search_refs, tg_client)
        search_rule = ChatRule(allow=search_allow, deny=frozenset())
    else:
        search_rule = None

    deny_types = frozenset(chats.get("deny_types", []))
    denied_tools = frozenset(config.get("tools", {}).get("deny", []))

    max_depth = None
    depth_str = config.get("history", {}).get("max_depth")
    if depth_str:
        max_depth = _parse_duration(depth_str)

    mention_only = config.get("mention_only", False)

    print(f"ACL policy loaded from {config_path}")
    return Policy(
        read_chats=read_rule,
        write_chats=write_rule,
        search_chats=search_rule,
        deny_types=deny_types,
        denied_tools=denied_tools,
        max_history_depth=max_depth,
        mention_only=mention_only,
    )


def _is_read_tool(tool) -> bool:
    annotations = getattr(tool, "annotations", None)
    if annotations is None:
        return False
    return getattr(annotations, "readOnlyHint", False) is True


def _extract_chat_ids(tool_name: str, kwargs: dict) -> list:
    if tool_name in DUAL_CHAT_TOOLS:
        params = DUAL_CHAT_TOOLS[tool_name]
        return [kwargs.get(p) for p in params if kwargs.get(p) is not None]

    for param in CHAT_ID_PARAMS:
        val = kwargs.get(param)
        if val is not None:
            return [val]

    return []


def _filter_mention_only(result: str) -> str:
    if not result:
        return result
    filtered = []
    keep_current = True
    seen_message = False
    for line in result.split("\n"):
        if line.startswith("ID: "):
            seen_message = True
            meta = line.split(" | Message: ", 1)[0] if " | Message: " in line else line
            keep_current = " | @you" in meta
            if keep_current:
                filtered.append(line)
        elif not seen_message:
            filtered.append(line)
        elif keep_current:
            filtered.append(line)
    return "\n".join(filtered) if filtered else "No messages matching mention filter."


async def _resolve_chat_id(chat_id: Any, entity_cache: EntityTypeCache) -> str:
    cid = str(chat_id)
    try:
        int(cid)
        return cid
    except (ValueError, TypeError):
        pass
    try:
        entity = await entity_cache._client.get_entity(chat_id)
        return str(entity.id)
    except Exception:
        return cid


def _make_acl_wrapper(
    original_fn: Callable,
    tool_name: str,
    tool_obj: Any,
    policy: Policy,
    entity_cache: EntityTypeCache,
) -> Callable:
    is_read = _is_read_tool(tool_obj)

    async def wrapper(**kwargs):
        if tool_name in policy.denied_tools:
            return f"Access denied: tool '{tool_name}' is blocked by ACL policy."

        if tool_name in GLOBAL_TOOLS:
            return await original_fn(**kwargs)

        if tool_name in LIST_CHAT_TOOLS:
            broadened_kwargs, trim_spec = _broaden_list_chats_kwargs(tool_name, kwargs, policy)
            result = await original_fn(**broadened_kwargs)
            result = _filter_list_chats_result(result, policy, entity_cache)
            if trim_spec is not None:
                result = _trim_list_chats_result(result, trim_spec)
            return result

        if tool_name in SEARCH_TOOLS:
            chat_ids = _extract_chat_ids(tool_name, kwargs)
            rule = policy.search_chats or policy.read_chats
            for cid in chat_ids:
                resolved_cid = await _resolve_chat_id(cid, entity_cache)
                if not _check_rule(rule, resolved_cid):
                    return f"Access denied: chat {cid} is not allowed for search."
            result = await original_fn(**kwargs)
            if policy.mention_only and tool_name in MENTION_FILTER_TOOLS:
                result = _filter_mention_only(result)
            return result

        chat_ids = _extract_chat_ids(tool_name, kwargs)
        if not chat_ids:
            return await original_fn(**kwargs)

        rule = policy.read_chats if is_read else policy.write_chats
        for cid in chat_ids:
            resolved_cid = await _resolve_chat_id(cid, entity_cache)
            if policy.deny_types:
                entity_type = await entity_cache.get_type(cid)
                if entity_type and entity_type in policy.deny_types:
                    return f"Access denied: entity type '{entity_type}' is blocked by ACL policy."
            if not _check_rule(rule, resolved_cid):
                action = "read" if is_read else "write"
                return f"Access denied: chat {cid} is not allowed for {action}."

        if tool_name in HISTORY_TOOLS and policy.max_history_depth:
            kwargs = _inject_history_depth(kwargs, policy.max_history_depth)

        result = await original_fn(**kwargs)
        if policy.mention_only and tool_name in MENTION_FILTER_TOOLS:
            result = _filter_mention_only(result)
        return result

    return wrapper


def _filter_list_chats_result(
    result: str,
    policy: Policy,
    entity_cache: EntityTypeCache,
) -> str:
    if not result or result.startswith("No chats found"):
        return result

    rule = policy.read_chats
    if rule is None and not policy.deny_types:
        return result

    filtered = []
    for line in result.split("\n"):
        if not line.startswith("Chat ID:"):
            filtered.append(line)
            continue

        chat_id = line.split(",")[0].replace("Chat ID:", "").strip()
        if rule and not _check_rule(rule, chat_id):
            continue

        if policy.deny_types:
            type_part = [p for p in line.split(",") if "Type:" in p]
            if type_part:
                raw_type = type_part[0].split("Type:")[1].strip()
                normalized = _normalize_type_from_display(raw_type)
                if normalized in policy.deny_types:
                    continue

        filtered.append(line)

    return "\n".join(filtered) if filtered else "No chats found matching the criteria."


def _broaden_list_chats_kwargs(
    tool_name: str,
    kwargs: dict,
    policy: Policy,
) -> tuple[dict, Optional[dict]]:
    """Bump fetch size so ACL-allowed chats reachable past the user's small limit are surfaced.

    Returns (kwargs_for_original_fn, trim_spec_or_None). trim_spec carries the
    user's original pagination so the post-ACL result can be cut back to size.
    """
    rule = policy.read_chats
    if rule is None or not rule.allow:
        return kwargs, None

    broadened = dict(kwargs)
    if tool_name == "list_chats":
        user_limit = kwargs.get("limit", 20) or 20
        broadened["limit"] = max(user_limit, LIST_CHAT_BROAD_LIMIT)
        return broadened, {"tool": "list_chats", "limit": user_limit}

    user_page = kwargs.get("page", 1) or 1
    user_page_size = kwargs.get("page_size", 20) or 20
    broadened["page"] = 1
    broadened["page_size"] = max(user_page * user_page_size, LIST_CHAT_BROAD_LIMIT)
    return broadened, {"tool": "get_chats", "page": user_page, "page_size": user_page_size}


def _trim_list_chats_result(result: str, trim_spec: dict) -> str:
    if not result or result.startswith("No chats found"):
        return result

    chat_lines = [line for line in result.split("\n") if line.startswith("Chat ID:")]

    if trim_spec["tool"] == "list_chats":
        chat_lines = chat_lines[: trim_spec["limit"]]
    else:
        start = (trim_spec["page"] - 1) * trim_spec["page_size"]
        end = start + trim_spec["page_size"]
        if start >= len(chat_lines):
            return "Page out of range."
        chat_lines = chat_lines[start:end]

    if not chat_lines:
        return "No chats found matching the criteria."
    return "\n".join(chat_lines)


def _normalize_type_from_display(display_type: str) -> str:
    display_type = display_type.lower()
    if display_type == "user":
        return "user"
    if display_type in ("group", "group (basic)", "supergroup"):
        return "group"
    if display_type == "channel":
        return "channel"
    return display_type


def _inject_history_depth(kwargs: dict, max_depth: timedelta) -> dict:
    kwargs = dict(kwargs)
    if "from_date" not in kwargs and "offset_date" not in kwargs:
        cutoff = datetime.now() - max_depth
        kwargs["from_date"] = cutoff.strftime("%Y-%m-%d")
    return kwargs


def install_acl(mcp_server: Any, policy: Policy, entity_cache: EntityTypeCache) -> None:
    tools = mcp_server._tool_manager._tools
    wrapped_count = 0
    for name, tool in tools.items():
        original_fn = tool.fn
        tool.fn = _make_acl_wrapper(original_fn, name, tool, policy, entity_cache)
        wrapped_count += 1
    print(f"ACL installed: {wrapped_count} tools wrapped.")

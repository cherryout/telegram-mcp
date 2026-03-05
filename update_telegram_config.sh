#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"
CONFIG="$HOME/.claude.json"

if [ ! -f "$ENV_FILE" ]; then
  echo "Error: $ENV_FILE not found"
  exit 1
fi

if [ ! -f "$CONFIG" ]; then
  echo "Error: $CONFIG not found"
  exit 1
fi

get_env() {
  grep "^$1=" "$ENV_FILE" | head -1 | cut -d'=' -f2-
}

API_ID=$(get_env TELEGRAM_API_ID)
API_HASH=$(get_env TELEGRAM_API_HASH)
SESSION_STRING=$(get_env TELEGRAM_SESSION_STRING)

if [ -z "$API_ID" ] || [ -z "$API_HASH" ] || [ -z "$SESSION_STRING" ]; then
  echo "Error: TELEGRAM_API_ID, TELEGRAM_API_HASH, and TELEGRAM_SESSION_STRING must be set in $ENV_FILE"
  exit 1
fi

cp "$CONFIG" "$CONFIG.bak"

python3 -c "
import json, sys

config_path = sys.argv[1]
api_id = sys.argv[2]
api_hash = sys.argv[3]
session = sys.argv[4]

with open(config_path) as f:
    data = json.load(f)

tg = data.get('mcpServers', {}).get('telegram')
if not tg:
    print('Error: telegram MCP server not found in config')
    sys.exit(1)

tg['env']['TELEGRAM_API_ID'] = api_id
tg['env']['TELEGRAM_API_HASH'] = api_hash
tg['env']['TELEGRAM_SESSION_STRING'] = session

with open(config_path, 'w') as f:
    json.dump(data, f, indent=2)
" "$CONFIG" "$API_ID" "$API_HASH" "$SESSION_STRING"

echo "Updated ~/.claude.json from $ENV_FILE"
echo "Restart Claude Code to apply."

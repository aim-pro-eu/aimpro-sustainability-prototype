#!/bin/sh
# Starts VS Code with the coding agent in an isolated, offline profile:
#  - its own user data and extensions folders, so no installed extension (Copilot, Continue, ...) is loaded;
#  - VS Code's built-in AI features, telemetry, updates and online lookups turned off (offline/settings.json);
#  - every web request of VS Code itself goes to a proxy that does not exist (127.0.0.1:9), so nothing can leave the
#    machine; requests to this machine bypass it, so the agent still reaches the gateway;
#  - the agent itself talks only to the local AIM-PRO gateway, which forwards only to local Ollama models.
# Start the AIM-PRO server first (python3 server.py in aimpro_prototype). Usage: ./run_offline.sh [folder]
HERE=$(cd "$(dirname "$0")" && pwd)
PROFILE="$HERE/.offline-profile"
mkdir -p "$PROFILE/User" "$PROFILE/extensions"
cp "$HERE/offline/settings.json" "$PROFILE/User/settings.json"
CODE="/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
exec "$CODE" --new-window --user-data-dir "$PROFILE" --extensions-dir "$PROFILE/extensions" --proxy-server=http://127.0.0.1:9 \
  --extensionDevelopmentPath "$HERE" "${1:-$HERE/sample}"

#!/usr/bin/env bash
# Sets up the virtual environment (if needed), makes sure no leftover
# instance of this app is still holding a port from a previous run, and
# starts a single fresh session every time.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Same primary + fallback ports app.py itself tries, in the same order —
# kept here too so a stale process from a PREVIOUS run.sh invocation can
# never silently bump today's session onto a fallback port the way it
# did before this script cleaned up after itself.
CANDIDATE_PORTS=(5050 5051 8080 8000 5000)

echo "==> Wallet Risk Monitor — starting a fresh session"

# --- 1. Clear out anything left over from a previous run ---
echo "==> Checking for a leftover instance of this app..."
killed_any=0
for port in "${CANDIDATE_PORTS[@]}"; do
    # One PID per line — looped individually rather than passed to `ps -p`
    # as a single (possibly multi-line) string, in case more than one
    # process is somehow bound to the same port.
    while IFS= read -r pid; do
        [ -z "$pid" ] && continue
        cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
        # Only touch it if it actually looks like THIS app (its command
        # line mentions app.py) — never kill an unrelated program that
        # happens to be using one of these ports. Matched case-insensitively
        # via tr, not bash's ${var,,} (unsupported on macOS's default bash
        # 3.2): the interpreter binary itself is often "Python" (capital
        # P) on macOS, not "python".
        cmd_lower="$(echo "$cmd" | tr '[:upper:]' '[:lower:]')"
        if [[ "$cmd_lower" == *"app.py"* ]]; then
            echo "    - found a previous session on port $port (pid $pid) — stopping it"
            kill -9 "$pid" 2>/dev/null || true
            killed_any=1
        else
            echo "    - WARNING: port $port is in use by something else (pid $pid: ${cmd:-unknown}), not this app — leaving it alone."
            echo "      If the app fails to start below, that port may need to be freed manually."
        fi
    done <<< "$(lsof -ti ":$port" 2>/dev/null || true)"
done
if [ "$killed_any" -eq 1 ]; then
    sleep 1  # give the OS a moment to actually release the port
    echo "    Done — previous session(s) stopped."
else
    echo "    Nothing to clean up."
fi

# --- 2. Set up the virtual environment ---
if [ ! -d "venv" ]; then
    echo "==> No virtual environment found — creating one (first run only)..."
    if ! python3 -m venv venv; then
        echo "ERROR: could not create a virtual environment. Is python3 installed?" >&2
        exit 1
    fi
fi

source venv/bin/activate

echo "==> Checking dependencies (fast if already installed)..."
if ! pip install -q -r requirements.txt; then
    echo "ERROR: failed to install dependencies. Check the output above for details." >&2
    exit 1
fi

# --- 3. Start the app ---
echo "==> Launching the server (it will print the exact URL below — use that one)..."
echo "    Press Ctrl+C to stop."
echo
exec python3 app.py

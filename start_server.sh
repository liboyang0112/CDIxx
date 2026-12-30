#!/bin/bash
# start_server.sh — ensure server_run is up; if down, clear the stale socket and relaunch.
# Invoked by html/inc/common.php when a request to server_run fails (srv_req status 0).
# Safe to call repeatedly: a live server is a no-op; flock allows only one starter at a time.
#
# Why the cleanup is required: server_run has a single-instance guard (util/server.cpp) —
# if /tmp/cdixx_server.sock already exists (even stale from a crash), it quits instead of
# starting. So we remove the stale cdixx files before launching. We only reach that point
# with the server confirmed down, so a live socket is never removed.
set -u
HERE="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
# env.sh is an interactive setup script and trips `set -u`; source it with nounset off.
set +u
# shellcheck source=./env.sh
source "$HERE/env.sh" >/dev/null 2>&1 || true   # LD_LIBRARY_PATH + PATH so server_run loads its libs
set -u

SOCK="/tmp/cdixx_server.sock"
BIN="$HERE/bin/server_run"
LOCK="/tmp/.cdixx-server.lock"      # dotfile: survives the /tmp/cdixx* cleanup below
LOG="/tmp/.cdixx-server.log"

alive() { curl -s --max-time 2 --unix-socket "$SOCK" "http://localhost/" >/dev/null 2>&1; }

alive && exit 0                                   # already serving — nothing to do

exec 9>"$LOCK"                                   # serialize starters
flock -n 9 || exit 0                              # another worker is bringing it up; bail
alive && exit 0                                   # re-check under the lock (may have come up)

rm -f /tmp/cdixx*                                 # clear stale socket(s); dotfile lock/log untouched

setsid "$BIN" >>"$LOG" 2>&1 </dev/null &          # detached; outlives this request

for _ in $(seq 1 60); do                          # wait for readiness (GPU init can take seconds)
  alive && exit 0
  sleep 0.5
done
exit 1                                            # not ready within ~30s
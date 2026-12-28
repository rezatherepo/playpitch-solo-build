#!/usr/bin/env bash
# Run inside a disposable CPU-only container with networking disabled except loopback.
set -euo pipefail
umask 077
cd /tmp
ssh-keygen -q -t ed25519 -N '' -f /tmp/client
export PP_OWNER_SSH_PUBLIC_KEY="$(cut -d' ' -f1-2 /tmp/client.pub)"
/opt/solo/start-pod.sh >/tmp/sshd.log 2>&1 &
daemon=$!
trap 'kill "$daemon" 2>/dev/null || true' EXIT
for _ in {1..40}; do
  if grep -q 'Server listening on' /tmp/sshd.log; then break; fi
  kill -0 "$daemon" 2>/dev/null || { cat /tmp/sshd.log >&2; exit 1; }
  sleep .25
done
printf '127.0.0.1 %s\n' "$(cut -d' ' -f1-2 /run/solo-host-ed25519.pub)" > /tmp/known_hosts
client=(ssh -T -i /tmp/client -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile=/tmp/known_hosts -o IdentitiesOnly=yes solo@127.0.0.1)
expect_exit() {
  local result=0
  "${client[@]}" "$2" </dev/null >/tmp/out 2>/tmp/err || result=$?
  if [[ "$result" != "$1" ]]; then cat /tmp/err /tmp/sshd.log >&2; exit 1; fi
  test ! -s /tmp/out
}
expect_exit 64 'id'
expect_exit 1 'bash ~/playpitch-solo/remote.sh render'
expect_exit 1 'bash ~/playpitch-solo/remote.sh check'
grep -q 'flownet.pkl\|preview-models' /tmp/err || { cat /tmp/err >&2; exit 1; }
test ! -e /run/solo/spent
mkdir /run/solo/spent
expect_exit 73 'bash ~/playpitch-solo/remote.sh render'
echo 'Restricted SSH, missing-assets and one-attempt gates verified in CPU isolation.'

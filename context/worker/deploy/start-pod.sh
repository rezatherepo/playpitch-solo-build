#!/bin/bash
# Direct TCP SSH. No shell, PTY, forwarding, SFTP or passwords.
set -euo pipefail
umask 077
key="$(printenv PP_OWNER_SSH_PUBLIC_KEY)"
[[ "$key" =~ ^ssh-ed25519\ [A-Za-z0-9+/]+=*$ ]] || {
  echo 'Provide one OpenSSH Ed25519 public key without its comment' >&2
  exit 2
}
install -d -m 0755 /run/sshd
install -d -m 0700 -o solo -g solo /run/solo
printf 'restrict %s\n' "$key" > /etc/ssh/solo_authorized_keys
chmod 0644 /etc/ssh/solo_authorized_keys
ssh-keygen -lf /etc/ssh/solo_authorized_keys >/dev/null
unset PP_OWNER_SSH_PUBLIC_KEY key
# Keep host private keys on the running instance only.
if [[ ! -f /run/solo-host-ed25519 ]]; then
  ssh-keygen -q -t ed25519 -N '' -f /run/solo-host-ed25519
fi
echo 'Verify this host key in the authenticated Pod logs before trusting the host:'
ssh-keygen -lf /run/solo-host-ed25519.pub
cat /run/solo-host-ed25519.pub
exec /usr/sbin/sshd -D -e -f /dev/null -h /run/solo-host-ed25519 -p 22 \
  -o AllowUsers=solo -o PermitRootLogin=no -o PubkeyAuthentication=yes \
  -o AuthorizedKeysFile=/etc/ssh/solo_authorized_keys -o AuthenticationMethods=publickey \
  -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o UsePAM=no \
  -o PermitUserEnvironment=no -o PermitUserRC=no -o DisableForwarding=yes \
  -o PermitTTY=no -o MaxSessions=1 -o ForceCommand=/opt/solo/dispatch.sh

#!/bin/bash
set -euo pipefail
umask 077
key="$(printenv PP_OWNER_SSH_PUBLIC_KEY)"
[[ "$key" =~ ^ssh-ed25519\ [A-Za-z0-9+/]+=*$ ]] || {
  echo 'Provide one OpenSSH Ed25519 public key without its comment' >&2
  exit 2
}
install -d -m 0755 /run/sshd
install -d -m 0700 /root/.ssh
printf '%s\n' "$key" > /root/.ssh/authorized_keys
chmod 0600 /root/.ssh/authorized_keys
ssh-keygen -lf /root/.ssh/authorized_keys >/dev/null
unset PP_OWNER_SSH_PUBLIC_KEY key
if [[ ! -f /run/solo-host-ed25519 ]]; then
  ssh-keygen -q -t ed25519 -N '' -f /run/solo-host-ed25519
fi
echo 'Verify this host key in the authenticated Pod logs before trusting the host:'
ssh-keygen -lf /run/solo-host-ed25519.pub
cat /run/solo-host-ed25519.pub
exec /usr/sbin/sshd -D -e -f /dev/null -h /run/solo-host-ed25519 -p 22 \
  -o AllowUsers=root -o PermitRootLogin=prohibit-password -o PubkeyAuthentication=yes \
  -o AuthorizedKeysFile=/root/.ssh/authorized_keys -o AuthenticationMethods=publickey \
  -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o UsePAM=no \
  -o PermitUserEnvironment=no -o DisableForwarding=yes

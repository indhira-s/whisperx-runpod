#!/bin/bash
# RunPod entrypoint: trust the injected PUBLIC_KEY, start sshd, stay alive.
set -e
mkdir -p /root/.ssh
if [ -n "$PUBLIC_KEY" ]; then
  echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
fi
chmod 700 /root/.ssh 2>/dev/null || true
chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true
sed -i 's/#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config
sed -i 's/#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
service ssh start 2>/dev/null || /usr/sbin/sshd
echo "whisperx-runpod container ready (sshd up)"
sleep infinity

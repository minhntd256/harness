#!/usr/bin/env bash
# Install Docker Engine (docker-ce) inside WSL2 Ubuntu-24.04 per docs.docker.com/engine/install/ubuntu.
# Requires sudo (asks for your password). Usage:  bash scripts/01_install_docker.sh
set -euo pipefail
if command -v docker >/dev/null && sudo docker info >/dev/null 2>&1; then
  echo "Docker already installed and running."; exit 0
fi
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
sudo docker run --rm hello-world | grep -q "Hello from Docker" && echo "OK: Docker works."
echo "Then run in PowerShell:  wsl --shutdown   (so the docker group applies), and reopen WSL."

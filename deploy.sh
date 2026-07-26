#!/usr/bin/env bash
# deploy.sh — Deploy train.py + submissions.py to RedTeam Subnet 61 (flowprint_v1)
#
# Usage:
#   1. Copy this script, train.py, and submissions.py to your Ubuntu VPS
#   2. chmod +x deploy.sh
#   3. ./deploy.sh
#
# Prerequisites on the VPS:
#   - Docker & Docker Compose installed
#   - git installed
#   - Bittensor wallet "myown" with hotkey "myown" already registered on sn61
#   - Docker Hub PAT from Pat (for xiong1129 account)

set -euo pipefail

# ─── Configuration ───────────────────────────────────────────────────────────
DOCKER_USER="xiong1129"
DOCKER_REPO="flowprint-miner"
DOCKER_TAG="latest"
DOCKER_IMAGE="${DOCKER_USER}/${DOCKER_REPO}:${DOCKER_TAG}"

WALLET_NAME="myown"
HOTKEY_NAME="myown"
WALLET_DIR="${HOME}/.bittensor/wallets"

CHALLENGE_NAME="flowprint_v1"
SUBNET_NETUID=61

WORK_DIR="${HOME}/workspaces/projects/redteam61"
CHALLENGE_DIR="${WORK_DIR}/flowprint-challenge"
MINER_DIR="${WORK_DIR}/miner"

# ─── Script directory (where train.py & submissions.py should be) ────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ─── Colors ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ─── Pre-flight checks ──────────────────────────────────────────────────────
info "Checking prerequisites..."

command -v docker >/dev/null 2>&1 || error "Docker is not installed. Install it first: https://docs.docker.com/engine/install/ubuntu/"
docker compose version >/dev/null 2>&1 || error "Docker Compose is not available. Install the compose plugin."
command -v git >/dev/null 2>&1 || error "git is not installed."

[ -f "${SCRIPT_DIR}/train.py" ] || error "train.py not found in ${SCRIPT_DIR}"
[ -f "${SCRIPT_DIR}/submissions.py" ] || error "submissions.py not found in ${SCRIPT_DIR}"

# ─── Verify wallet exists ────────────────────────────────────────────────────
if [ ! -d "${WALLET_DIR}/${WALLET_NAME}" ]; then
    error "Wallet '${WALLET_NAME}' not found at ${WALLET_DIR}/${WALLET_NAME}. Create it first with btcli."
fi
info "Wallet '${WALLET_NAME}' found."

# ─── Step 1: Docker Hub login ────────────────────────────────────────────────
echo ""
info "=== Step 1: Docker Hub Login ==="
echo "You need a Docker Hub Personal Access Token (PAT) for the '${DOCKER_USER}' account."
echo "Ask Pat for the PAT if you don't have it yet."
echo ""
echo "Options:"
echo "  1) Login now (paste your PAT)"
echo "  2) Skip (already logged in)"
echo ""
read -rp "Choose [1/2]: " LOGIN_CHOICE

if [ "$LOGIN_CHOICE" = "1" ]; then
    read -rsp "Enter Docker Hub PAT for '${DOCKER_USER}': " DOCKER_PAT
    echo ""
    echo "${DOCKER_PAT}" | docker login -u "${DOCKER_USER}" --password-stdin
    info "Docker Hub login successful."
else
    info "Skipping Docker login. Make sure you're already logged in as '${DOCKER_USER}'."
fi

# ─── Step 2: Clone flowprint-challenge repo ─────────────────────────────────
echo ""
info "=== Step 2: Clone flowprint-challenge repo ==="
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

if [ -d "${CHALLENGE_DIR}" ]; then
    info "flowprint-challenge directory already exists, pulling latest..."
    cd "${CHALLENGE_DIR}"
    git pull || true
else
    # Skip LFS download — we only need the Dockerfile template, not the training CSV
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/RedTeamSubnet/flowprint-challenge.git
    cd "${CHALLENGE_DIR}"
fi

# ─── Step 3: Copy your train.py and submissions.py into the template ────────
echo ""
info "=== Step 3: Inject your solution files ==="
COMMIT_DIR="${CHALLENGE_DIR}/examples/miner_commit/src/commit"
mkdir -p "${COMMIT_DIR}"

cp -v "${SCRIPT_DIR}/train.py" "${COMMIT_DIR}/train.py"
cp -v "${SCRIPT_DIR}/submissions.py" "${COMMIT_DIR}/submissions.py"
info "Solution files copied to ${COMMIT_DIR}"

# ─── Step 4: Build Docker image ─────────────────────────────────────────────
echo ""
info "=== Step 4: Build Docker image ==="
cd "${CHALLENGE_DIR}/examples/miner_commit"

docker build -t "${DOCKER_IMAGE}" .
info "Docker image built: ${DOCKER_IMAGE}"

# ─── Step 5: Push Docker image ──────────────────────────────────────────────
echo ""
info "=== Step 5: Push Docker image to Docker Hub ==="
docker push "${DOCKER_IMAGE}"
info "Image pushed to ${DOCKER_IMAGE}"

# ─── Step 6: Get SHA256 digest ──────────────────────────────────────────────
echo ""
info "=== Step 6: Get SHA256 digest ==="
REPO_DIGESTS=$(docker inspect --format='{{range .RepoDigests}}{{.}} {{end}}' "${DOCKER_IMAGE}")
DIGEST=""
for rd in $REPO_DIGESTS; do
    case "$rd" in
        "${DOCKER_USER}/${DOCKER_REPO}@sha256:"*) DIGEST="${rd#*@}"; break ;;
    esac
done
[ -n "${DIGEST}" ] || error "Could not extract SHA256 digest. Was the image pushed successfully?"
info "Digest: ${DIGEST}"

COMMIT_ENTRY="${CHALLENGE_NAME}---${DOCKER_USER}/${DOCKER_REPO}@${DIGEST}"
info "Commit entry: ${COMMIT_ENTRY}"

# ─── Step 7: Clone and configure miner node ─────────────────────────────────
echo ""
info "=== Step 7: Clone and configure miner node ==="
cd "${WORK_DIR}"

if [ -d "${MINER_DIR}" ]; then
    info "Miner directory already exists, pulling latest..."
    cd "${MINER_DIR}"
    git pull
else
    git clone https://github.com/RedTeamSubnet/miner.git
    cd "${MINER_DIR}"
fi

# Configure active_commit.yaml
COMMIT_FILE="${MINER_DIR}/volumes/configs/agent-miner/active_commit.yaml"
mkdir -p "$(dirname "${COMMIT_FILE}")"
echo "- ${COMMIT_ENTRY}" > "${COMMIT_FILE}"
info "active_commit.yaml configured:"
cat "${COMMIT_FILE}"

# Configure .env
ENV_FILE="${MINER_DIR}/.env"
cat > "${ENV_FILE}" <<EOF
# Environment
ENV=PRODUCTION
DEBUG=false
TZ=UTC

# Bittensor configs
# RT_BT_SUBNET_NETUID=${SUBNET_NETUID}

# Wallet configs — change to your actual wallet directory if different
RT_BTCLI_WALLET_DIR="${WALLET_DIR}"
RT_MINER_WALLET_NAME="${WALLET_NAME}"
RT_MINER_HOTKEY_NAME="${HOTKEY_NAME}"
RT_MINER_AXON_PORT=8091
EOF
info ".env configured with wallet='${WALLET_NAME}', hotkey='${HOTKEY_NAME}'"

# Configure personal_access_token.txt
PAT_FILE="${MINER_DIR}/volumes/configs/agent-miner/personal_access_token.txt"
mkdir -p "$(dirname "${PAT_FILE}")"

if [ "$LOGIN_CHOICE" = "1" ]; then
    echo "${DOCKER_PAT}" > "${PAT_FILE}"
    info "personal_access_token.txt written."
else
    warn "personal_access_token.txt not written (skipped login)."
    warn "Create it manually: echo '<your-pat>' > ${PAT_FILE}"
fi

# ─── Step 8: Start miner node ───────────────────────────────────────────────
echo ""
info "=== Step 8: Start miner node ==="
echo ""
echo "Configuration summary:"
echo "  Wallet:     ${WALLET_NAME}"
echo "  Hotkey:     ${HOTKEY_NAME}"
echo "  Subnet:     ${SUBNET_NETUID}"
echo "  Image:      ${DOCKER_IMAGE}"
echo "  Commit:     ${COMMIT_ENTRY}"
echo "  Miner dir:  ${MINER_DIR}"
echo ""
echo "The miner node will start and run in the background."
echo "It must stay running to submit solutions and earn rewards."
echo ""
read -rp "Start the miner node now? [y/N]: " START_CHOICE

if [ "$START_CHOICE" = "y" ] || [ "$START_CHOICE" = "Y" ]; then
    cd "${MINER_DIR}"
    docker compose up -d --remove-orphans --force-recreate
    echo ""
    info "Miner node started! Tailing logs (Ctrl+C to stop tailing, node keeps running)..."
    docker compose logs -f --tail 100
else
    echo ""
    info "To start later, run:"
    echo "  cd ${MINER_DIR}"
    echo "  docker compose up -d --remove-orphans --force-recreate"
    echo "  docker compose logs -f --tail 100"
fi

echo ""
info "=== Deployment complete ==="

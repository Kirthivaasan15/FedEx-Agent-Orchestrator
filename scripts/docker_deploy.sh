#!/usr/bin/env bash
# scripts/docker_deploy.sh
# One-command production deployment for the FedEx Demand Forecasting system.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
COMPOSE="docker-compose -f $PROJECT_ROOT/docker/docker-compose.yml"

echo "═══════════════════════════════════════════"
echo "  FedEx Demand Forecasting — Deployment    "
echo "═══════════════════════════════════════════"

step() { echo ""; echo "▶  $*"; }

# ── Step 1: Train models ──────────────────────────────────────────────────────
step "Step 1/3 — Training models (this may take several minutes) …"
$COMPOSE --profile training up --build training
echo "✓ Training complete."

# ── Step 2: Start API + Dashboard ─────────────────────────────────────────────
step "Step 2/3 — Starting API and Dashboard services …"
$COMPOSE up -d --build api app
echo "✓ Services started."

# ── Step 3: Health checks ─────────────────────────────────────────────────────
step "Step 3/3 — Waiting for health checks …"
sleep 12

check() {
  local name=$1 url=$2
  if python3 -c "import urllib.request; urllib.request.urlopen('$url')" 2>/dev/null; then
    echo "  ✓ $name is healthy"
  else
    echo "  ✗ $name health check failed — check logs with: $COMPOSE logs $name"
    exit 1
  fi
}

check "API"       "http://localhost:8000/health"
check "Dashboard" "http://localhost:8501/_stcore/health"

echo ""
echo "═══════════════════════════════════════════"
echo "  Deployment successful! 🚀               "
echo "═══════════════════════════════════════════"
echo "  Dashboard : http://localhost:8501        "
echo "  API Docs  : http://localhost:8000/docs   "
echo "  API Health: http://localhost:8000/health "
echo "  View logs : $COMPOSE logs -f            "
echo "  Stop all  : $COMPOSE down               "
echo "═══════════════════════════════════════════"

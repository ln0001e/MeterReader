#!/bin/bash
# Public tunnel for Meter Reader Web UI
# Usage: Run this in Git Bash or WSL
echo "Starting public tunnel..."
echo "Web UI is on http://localhost:7878"
echo ""
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 \
    -R 80:localhost:7878 serveo.net 2>&1

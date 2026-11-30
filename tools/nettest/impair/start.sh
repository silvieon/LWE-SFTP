#!/bin/sh
# Queue this netns's INGRESS from the test subnet (not the host/control IP 172.30.0.1) into impair.py.
# Ingress, not egress: holding a sender's own skbs trips TCP Small Queues and throttles it artificially.
set -e
DEV=${DEV:-eth0}
nft delete table ip impair 2>/dev/null || true
nft -f - <<NFT
table ip impair {
  chain pre {
    type filter hook prerouting priority -150; policy accept;
    ip saddr 172.30.0.1 return
    iifname "$DEV" ip saddr 172.30.0.0/24 queue num 0 bypass
  }
}
NFT
exec python -u /impair/impair.py

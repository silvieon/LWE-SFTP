"""Userspace netem: ingress packets of this netns -> NFQUEUE 0 -> scheduled verdicts.

Spec (JSON at /tmp/spec.json, re-read whenever it changes):
  delay_ms, jitter_ms   one-way delay, normal jitter (reorders like netem does)
  loss                  % random loss; loss_burst = % chance the next packet is lost too (Gilbert-ish)
  reorder               % of packets sent immediately (skip the delay), netem semantics
  corrupt               % with one byte flipped (TCP checksum turns it into loss)
  rate_kbit, limit      token-bucket serialisation, tail-drop above `limit` queued packets
  blackhole             drop everything
"""
import heapq, json, os, random, select, socket, struct, sys, time
from netfilterqueue import NetfilterQueue

SPEC = "/tmp/spec.json"
DUP_MARK = 0x99
spec, spec_mtime = {}, None
heap, seq = [], 0
last_dep = 0.0
last_sched = 0.0   # FIFO: jitter varies delay but (like a real path) doesn't reorder; use "reorder" for that
lost_prev = False
stats = dict(seen=0, drop=0, dup=0, corrupt=0, taildrop=0)



def load_spec():
    global spec, spec_mtime
    try:
        m = os.stat(SPEC).st_mtime
    except FileNotFoundError:
        spec, spec_mtime = {}, None
        return
    if m != spec_mtime:
        with open(SPEC) as f:
            spec = json.load(f)
        spec_mtime = m
        print("spec", spec, "stats", stats, flush=True)


def pct(name):
    return random.random() * 100 < spec.get(name, 0)


def on_packet(pkt):
    global seq, last_dep, lost_prev
    stats["seen"] += 1
    if spec.get("blackhole"):
        pkt.drop(); stats["drop"] += 1; return
    lose = pct("loss") or (lost_prev and random.random() * 100 < spec.get("loss_burst", 0))
    lost_prev = lose
    if lose:
        pkt.drop(); stats["drop"] += 1; return
    if len(heap) >= spec.get("limit", 10000):
        pkt.drop(); stats["taildrop"] += 1; return
    payload = pkt.get_payload()
    if pct("corrupt") and len(payload) > 40:
        b = bytearray(payload); i = random.randrange(20, len(b)); b[i] ^= 1 << random.randrange(8)
        pkt.set_payload(bytes(b)); stats["corrupt"] += 1
    now = time.monotonic()
    if pct("reorder"):
        d = 0.0
    else:
        d = max(0.0, random.gauss(spec.get("delay_ms", 0), spec.get("jitter_ms", 0))) / 1000
    t = now + d
    global last_sched
    if d and not spec.get("jitter_reorders"):
        t = max(t, last_sched)
        last_sched = t
    if spec.get("rate_kbit"):
        t = max(t, last_dep) + len(payload) * 8 / (spec["rate_kbit"] * 1000)
        last_dep = t
    if t <= now and not heap:
        pkt.accept()
    else:
        pkt.retain()
        seq += 1
        heapq.heappush(heap, (t, seq, pkt))


def main():
    nfq = NetfilterQueue()
    nfq.bind(0, on_packet, max_len=20000)
    fd = nfq.get_fd()
    last_check = 0
    while True:
        now = time.monotonic()
        if now - last_check > 0.3:
            load_spec(); last_check = now
        while heap and heap[0][0] <= now:
            _, _, p = heapq.heappop(heap)
            p.accept()
        timeout = 0.3 if not heap else max(0.0, min(0.3, heap[0][0] - now))
        r, _, _ = select.select([fd], [], [], timeout)
        if r:
            nfq.run(block=False)


if __name__ == "__main__":
    main()

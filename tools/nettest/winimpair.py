"""In-guest impairment for Windows (WinDivert via pydivert): same spec format as impair.py.

Intercepts test traffic (TCP to/from 172.30.0.2-254, excluding ssh on port 22) in BOTH directions,
so the Windows TCP stack itself sees loss / reordering / duplication / delay.
Spec file: C:\\impair_spec.json (re-read on change). Runs until killed.
"""
import heapq, json, os, random, threading, time
import pydivert

SPEC = r"C:\impair_spec.json"
FILTER = ("tcp and tcp.SrcPort != 22 and tcp.DstPort != 22 and "
          "((outbound and ip.DstAddr >= 172.30.0.2 and ip.DstAddr <= 172.30.0.254) or "
          "(inbound and ip.SrcAddr >= 172.30.0.2 and ip.SrcAddr <= 172.30.0.254))")

spec, mtime = {}, None
heap, seq, lock, cv = [], 0, threading.Lock(), threading.Condition(threading.Lock())
last_dep = {True: 0.0, False: 0.0}
last_sched = {True: 0.0, False: 0.0}
lost_prev = False


def load():
    global spec, mtime
    try:
        m = os.stat(SPEC).st_mtime
    except FileNotFoundError:
        spec, mtime = {}, None
        return
    if m != mtime:
        try:
            with open(SPEC) as f:
                spec = json.load(f)
            mtime = m
        except ValueError:
            pass


def pct(k):
    return random.random() * 100 < spec.get(k, 0)


def sender(w):
    while True:
        with cv:
            while not heap or heap[0][0] > time.monotonic():
                cv.wait(None if not heap else max(0, heap[0][0] - time.monotonic()))
            _, _, pkt = heapq.heappop(heap)
        try:
            w.send(pkt)
        except OSError:
            pass


def reloader():
    while True:
        load()
        time.sleep(0.3)


def main():
    global seq, lost_prev
    with pydivert.WinDivert(FILTER, queue_len=8192, queue_time=2000) as w:
        threading.Thread(target=sender, args=(w,), daemon=True).start()
        last = 0.0
        threading.Thread(target=reloader, daemon=True).start()
        for pkt in w:
            if spec.get("blackhole"):
                continue
            lose = pct("loss") or (lost_prev and random.random() * 100 < spec.get("loss_burst", 0))
            lost_prev = lose
            if lose:
                continue
            if pct("corrupt") and pkt.payload and len(pkt.payload) > 2:
                b = bytearray(pkt.payload); b[random.randrange(len(b))] ^= 1
                pkt.payload = bytes(b)  # pydivert recalculates checksums on send; real corruption is
                # caught by TCP checksum and only manifests as loss, so treat it as loss instead:
                continue
            now = time.monotonic()
            d = 0 if pct("reorder") else max(0, random.gauss(spec.get("delay_ms", 0), spec.get("jitter_ms", 0))) / 1000
            t = now + d
            if d and not spec.get("jitter_reorders"):
                t = max(t, last_sched[pkt.is_outbound]); last_sched[pkt.is_outbound] = t
            if spec.get("rate_kbit"):
                ob = pkt.is_outbound
                t = max(t, last_dep[ob]) + len(pkt.raw) * 8 / (spec["rate_kbit"] * 1000)
                last_dep[ob] = t
            copies = 2 if pct("dup") else 1
            with cv:
                for _ in range(copies):
                    seq += 1
                    heapq.heappush(heap, (t, seq, pkt))
                cv.notify()


if __name__ == "__main__":
    load()
    main()

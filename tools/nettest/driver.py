"""Cross-platform adverse-network test matrix for LWE-SFTP.

Nodes: Linux containers (docker exec) and a Windows VM (ssh). Every (client, server) pair runs the
identical command set under each netem profile, plus fault-injection scenarios.
"""
import base64, json, os, subprocess, sys, time

S = os.path.dirname(os.path.abspath(__file__))
VMDIR = os.path.expanduser(os.environ.get("LWE_VMDIR", "~/VMs/lwe-win2025"))
WINKEY = os.path.join(VMDIR, "testkey")
PORT = 4422
SINKPORT = 4430


class Node:
    def call(self, action, timeout=900, **kw):
        b = base64.b64encode(json.dumps({"action": action, **kw}).encode()).decode()
        p = subprocess.run(self.cmd(b), capture_output=True, text=True, timeout=timeout)
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if not lines:
            raise RuntimeError(f"{self.name} {action}: no reply. rc={p.returncode} out={p.stdout[-500:]} err={p.stderr[-800:]}")
        r = json.loads(lines[-1])
        if not r.get("ok"):
            raise RuntimeError(f"{self.name} {action}: {r}")
        return r

    def netem(self, spec):
        """spec: dict for impair.py running in sidecar imp-<name> (shares this node's netns); {} = clear."""
        c = f"cat > /tmp/spec.json <<'X'\n{json.dumps(spec)}\nX" if spec else "rm -f /tmp/spec.json"
        subprocess.run(["docker", "exec", f"imp-{self.name}", "sh", "-c", c], check=True, capture_output=True)

    def sh(self, c):
        subprocess.run(["docker", "exec", self.container, "sh", "-c", c], check=True, capture_output=True)


class Lin(Node):
    def __init__(self, name, container, ip):
        self.name, self.container, self.ip, self.os = name, container, ip, "linux"
        self.devs = ["eth0"]
        subprocess.run(["docker", "cp", f"{S}/agent.py", f"{container}:/home/tester/agent.py"], check=True)

    def cmd(self, b):
        return ["docker", "exec", "-u", "tester", self.container, "python", "/home/tester/agent.py", b]


class Win(Node):
    def __init__(self, name, container, ip, devs):
        self.name, self.container, self.ip, self.os, self.devs = name, container, ip, "windows", devs
        for f in ("agent.py", "winimpair.py"):
            subprocess.run(["scp", *self.sshopts(), f"{S}/{f}", f"tester@{ip}:{f}"], check=True, capture_output=True)
        self.call("write_abs", path=r"C:\impair_spec.json", text="{}")
        self.call("bg", name="winimpair", script=r"C:\Users\tester\winimpair.py")

    def sshopts(self):
        return ["-q", "-i", WINKEY, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20"]

    def cmd(self, b):
        return ["ssh", *self.sshopts(), f"tester@{self.ip}", f"python agent.py {b}"]

    def netem(self, spec):
        """Impair inside the guest (WinDivert, both directions) so the Windows TCP stack sees it."""
        self.call("write_abs", path=r"C:\impair_spec.json", text=json.dumps(spec or {}))


PROFILES = {  # per-direction ingress impairment (impair.py), applied on both endpoints; (spec, big file MB)
    "clean":   ({}, 16),
    "wan":     ({"delay_ms": 80, "jitter_ms": 20}, 16),                                   # ~160ms RTT, jittery
    "lossy":   ({"delay_ms": 40, "loss": 5}, 4),
    "reorder": ({"delay_ms": 20, "reorder": 25, "corrupt": 0.5}, 16),
    "slow":    ({"delay_ms": 150, "rate_kbit": 2000, "limit": 200}, 4),                    # satellite-ish, bufferbloat cap
    "brutal":  ({"delay_ms": 100, "jitter_ms": 50, "loss": 15, "loss_burst": 25}, 1),
}

results = []


def record(pair, profile, test, ok, detail=""):
    results.append({"pair": pair, "profile": profile, "test": test, "ok": ok, "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {pair:16} {profile:8} {test:22} {detail}", flush=True)


def run(cli, argv, stdin="", timeout=600):
    b = base64.b64encode(json.dumps({"action": "run", "argv": argv, "stdin": stdin, "timeout": timeout}).encode()).decode()
    p = subprocess.run(cli.cmd(b), capture_output=True, text=True, timeout=timeout + 120)
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])


def ok_rc(r):
    return r["rc"] == 0


def short(r):
    return f"rc={r['rc']} {r['secs']}s " + (r["err"].strip().splitlines() or [""])[-1][:160]


def functional(cli, srv, host, profile, big_mb):
    """The identical command set every pair runs."""
    pair = f"{cli.name}->{srv.name}"
    src = cli.call("mkdata", big_mb=big_mb)["manifest"]
    srv.call("reset")  # empty server root (also wipes srv on cli if same node; mkdata again then)
    if cli is srv:
        src = cli.call("mkdata", big_mb=big_mb)["manifest"]
    tgt = f"tester@{host}:"
    t = 900

    # baseline: plain TCP over the same impaired path, same size as big.bin
    try:
        b = cli.call("tcpbench", host=host, port=SINKPORT, mb=big_mb)
        base = b["secs"]
    except Exception as e:
        base = None
    record(pair, profile, "raw TCP baseline", base is not None, f"{big_mb}MB in {base}s")

    # 0 scp semantics: trailing slash on a missing remote dir must fail, not create a file
    r = run(cli, ["lscp", "-q", "--strict-host", "old.txt", tgt + "missing/"], timeout=t)
    isfile = srv.call("manifest", root="srv/missing")["manifest"]
    record(pair, profile, "lscp to missing dir/", r["rc"] != 0 and isfile is None, short(r) + (" (created FILE 'missing')" if isfile else ""))

    r = run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin="mkdir up\n", timeout=t)
    record(pair, profile, "lsftp connect+mkdir", ok_rc(r), short(r))

    # 1 upload single file
    r = run(cli, ["lscp", "-q", "--strict-host", "big.bin", tgt + "up/"], timeout=t)
    m = srv.call("manifest", root="srv/up/big.bin")["manifest"]
    record(pair, profile, "lscp upload", ok_rc(r) and m == {"": src["big.bin"]}, short(r))

    # 2 download single file
    r = run(cli, ["lscp", "-q", "--strict-host", tgt + "up/big.bin", "dl.bin"], timeout=t)
    m = cli.call("manifest", root="cli/dl.bin")["manifest"]
    record(pair, profile, "lscp download", ok_rc(r) and m == {"": src["big.bin"]}, short(r))

    # 3 recursive upload
    r = run(cli, ["lscp", "-q", "-r", "--strict-host", "tree", tgt + "up/"], timeout=t)
    m = srv.call("manifest", root="srv/up/tree")["manifest"]
    want = {k[5:]: v for k, v in src.items() if k.startswith("tree/")}
    record(pair, profile, "lscp -r upload", ok_rc(r) and m == want, short(r) + ("" if m == want else f" got {len(m or {})}/{len(want)} files"))

    # 4 recursive download
    r = run(cli, ["lscp", "-q", "-r", "--strict-host", tgt + "up/tree", "tree_dl"], timeout=t)
    m = cli.call("manifest", root="cli/tree_dl")["manifest"]
    record(pair, profile, "lscp -r download", ok_rc(r) and m == want, short(r) + ("" if m == want else f" got {len(m or {})}/{len(want)} files"))

    # 5 preserve mtime round trip
    r1 = run(cli, ["lscp", "-q", "-p", "--strict-host", "old.txt", tgt + "up/old.txt"], timeout=t)
    r2 = run(cli, ["lscp", "-q", "-p", "--strict-host", tgt + "up/old.txt", "old_back.txt"], timeout=t)
    mt_s = srv.call("manifest", root="srv/up/old.txt").get("mtime")
    mt_c = cli.call("manifest", root="cli/old_back.txt").get("mtime")
    record(pair, profile, "lscp -p (mtime)", ok_rc(r1) and ok_rc(r2) and mt_s == mt_c == 1_000_000_000,
           f"{short(r2)} srv={mt_s} back={mt_c}")

    # 6 lsftp batch: the full command vocabulary
    batch = "\n".join([
        "pwd", "mkdir work", "cd work", "put old.txt", "put -r tree", "ls", "ls tree/a",
        "rename old.txt renamed.txt", "get renamed.txt got.txt", "get -r tree tree_lsftp",
        "rm renamed.txt", "-rm does-not-exist", "mkdir gone", "rmdir gone", "lpwd", "lls", "cd ..", "ls", "exit",
    ]) + "\n"
    r = run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin=batch, timeout=t)
    got = cli.call("manifest", root="cli/got.txt")["manifest"]
    tl = cli.call("manifest", root="cli/tree_lsftp")["manifest"]
    sm = srv.call("manifest", root="srv/work")["manifest"]
    good = ok_rc(r) and got == {"": src["old.txt"]} and tl == want and sm == {"tree/" + k: v for k, v in want.items()}
    record(pair, profile, "lsftp batch", good, short(r) + ("" if good else f" got={bool(got)} tree={tl == want} srv={len(sm or {})}"))

    # 7 failing batch command must abort with rc!=0
    r = run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin="rm nope\nmkdir shouldnt\n", timeout=t)
    ex = srv.call("exists", paths=["srv/shouldnt"])["exists"]["srv/shouldnt"]
    record(pair, profile, "lsftp batch abort", r["rc"] != 0 and not ex, short(r))

    lo = cli.call("leftovers")["files"] + ([] if cli is srv else srv.call("leftovers")["files"])
    record(pair, profile, "no temp leftovers", not lo, str(lo)[:200])


def shapers(cli, srv):
    """Where to impair so each direction is impaired exactly once: both Linux ingresses, or (for a pair
    with Windows) WinDivert inside the guest, both directions, so the Windows TCP stack is the one coping."""
    w = [n for n in (cli, srv) if n.os == "windows"]
    return w[:1] if w else [cli, srv]


def wait_exit(cli, limit):
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        st = cli.call("proc")
        if st["rc"] is not None:
            return st, round(time.monotonic() - t0, 1)
        time.sleep(2)
    return cli.call("proc"), None


def faults(cli, srv, host, pubkeys, hang_limit=180):
    """Fault injection mid-transfer. Every endpoint's egress is rate limited so transfers last long enough."""
    pair = f"{cli.name}->{srv.name}"
    nodes = [cli, srv]
    slow = {"delay_ms": 30, "rate_kbit": 4000, "limit": 300}
    big = cli.call("mkdata", big_mb=12)["manifest"]["big.bin"]
    srv.call("reset"); cli.call("mkdata", big_mb=12)
    run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin="mkdir up\n")
    up = ["lscp", "-q", "--strict-host", "big.bin", f"tester@{host}:up/big.bin"]
    down = ["lscp", "-q", "--strict-host", f"tester@{host}:up/big.bin", "dl.bin"]

    def setall(spec):
        for n in shapers(cli, srv):
            n.netem(spec)

    try:
        # A. link outage for 20 s mid-upload, then recovers -> transfer must complete intact
        for name, argv, where, root in (("outage 20s upload", up, srv, "srv/up/big.bin"),
                                        ("outage 20s download", down, cli, "cli/dl.bin")):
            setall(slow); cli.call("spawn", argv=argv); time.sleep(6)
            setall({"blackhole": True}); time.sleep(20); setall(slow)
            st, secs = wait_exit(cli, 300)
            m = where.call("manifest", root=root)["manifest"]
            record(pair, "fault", name, st["rc"] == 0 and m == {"": big}, f"rc={st['rc']} after {secs}s {st['log'][-150:]!r}")

        # B. link dies for good mid-transfer -> client should give up on its own (not hang forever)
        setall(slow); cli.call("spawn", argv=up); time.sleep(6)
        setall({"blackhole": True})
        st, secs = wait_exit(cli, hang_limit)
        record(pair, "fault", f"dead link (<= {hang_limit}s)", secs is not None and st["rc"] != 0,
               f"rc={st['rc']} " + (f"exited after {secs}s" if secs is not None else f"STILL HUNG after {hang_limit}s") + f" {st['log'][-150:]!r}")
        setall({})
        if st["rc"] is None:
            cli.call("proc", kill=True)
        time.sleep(3)

        # C. client hard-killed mid-upload -> server cleans its temp file and keeps serving
        srv.call("reset") if srv is not cli else None
        if srv is not cli:
            run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin="mkdir up\n")
        setall(slow); cli.call("spawn", argv=up); time.sleep(6)
        cli.call("proc", kill=True); setall({}); time.sleep(5)
        lo = srv.call("leftovers")["files"]
        partial = srv.call("manifest", root="srv/up/big.bin")["manifest"]
        r = run(cli, ["lsftp", "--strict-host", "-b", "-", f"tester@{host}"], stdin="pwd\n")
        record(pair, "fault", "client killed mid-upload", not lo and partial is None and ok_rc(r),
               f"server leftovers={lo} partial_dst={partial is not None} reconnect={short(r)}")

        # D. server hard-killed mid-download -> client exits non-zero promptly, no partial/temp file locally
        run(cli, up)
        cli.call("reset"); cli.call("mkdata", big_mb=1)
        setall(slow); cli.call("spawn", argv=down); time.sleep(6)
        srv.call("server_kill")
        st, secs = wait_exit(cli, 60)
        setall({})
        dl = cli.call("exists", paths=["cli/dl.bin"])["exists"]["cli/dl.bin"]
        lo = cli.call("leftovers")["files"]
        record(pair, "fault", "server killed mid-download", st["rc"] not in (None, 0) and not dl and not lo,
               f"rc={st['rc']} after {secs}s dst_exists={dl} leftovers={lo} {st['log'][-150:]!r}")
        if st["rc"] is None:
            cli.call("proc", kill=True)
        srv.call("server_start", port=PORT, pubkeys=pubkeys)
    finally:
        setall({})


def main():
    only = sys.argv[1:]
    global PAIRS_FILTER
    PAIRS_FILTER = [o[6:] for o in only if o.startswith("pairs=")]
    only = [o for o in only if not o.startswith("pairs=")]
    lin1 = Lin("lin1", "lwe-lin1", "172.30.0.21")
    lin2 = Lin("lin2", "lwe-lin2", "172.30.0.22")
    nodes = [lin1, lin2]
    win = None
    if "nowin" not in only:
        win = Win("win", "lwe-win", "172.30.0.10", devs=os.environ.get("WIN_DEVS", "eth0").split(","))
        nodes.append(win)
    only = [o for o in only if o != "nowin"]

    # keys + servers + pinned host keys
    pubs = {n.name: n.call("client_init")["pubkey"] for n in nodes}
    hostkeys = {}
    for n in nodes:
        n.call("reset")
        r = n.call("server_start", port=PORT, pubkeys=list(pubs.values()))
        n.call("sink_start", port=SINKPORT)
        hostkeys[n.name] = r["hostkey"]
        print(f"server {n.name}: pid {r['pid']}", flush=True)
    for n in nodes:
        kh = []
        for s in nodes:
            ip = "127.0.0.1" if s is n else s.ip
            kh.append(f"[{ip}]:{PORT} {hostkeys[s.name]}")
        n.call("client_init", known_hosts=kh)

    pairs = [(lin1, lin2), (lin2, lin1)]
    if win:
        pairs += [(lin1, win), (win, lin2), (win, win)]
    if PAIRS_FILTER:
        keep = PAIRS_FILTER[0].split(",")
        pairs = [(c, s) for c, s in pairs if f"{c.name}->{s.name}" in keep]
    for prof, (spec, mb) in PROFILES.items():
        if only and prof not in only:
            continue
        print(f"== profile {prof}: {spec or '(none)'}", flush=True)
        for cli, srv in pairs:
            if cli is srv and spec:
                continue  # loopback can't be shaped
            host = "127.0.0.1" if cli is srv else srv.ip
            try:
                for n in shapers(cli, srv):
                    n.netem(spec)
                functional(cli, srv, host, prof, mb)
            except Exception as e:
                record(f"{cli.name}->{srv.name}", prof, "HARNESS ERROR", False, str(e)[:300])
            finally:
                for n in nodes:
                    n.netem({})

    if not only or "faults" in only:
        print("== fault injection", flush=True)
        pk = list(pubs.values())
        for cli, srv in pairs:
            if cli is srv:
                continue
            host = srv.ip
            try:
                faults(cli, srv, host, pk)
            except Exception as e:
                record(f"{cli.name}->{srv.name}", "fault", "HARNESS ERROR", False, str(e)[:300])

    with open(os.path.join(S, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    fails = [r for r in results if not r["ok"]]
    print(f"\n{len(results) - len(fails)}/{len(results)} passed")
    for r in fails:
        print("FAIL", r)


if __name__ == "__main__":
    main()

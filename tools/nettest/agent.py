"""Per-node test agent (Linux or Windows). Invoked as: python agent.py <base64-json>; prints one JSON line.

Keeps every node's behaviour identical: the driver sends the same argv for lscp/lsftp everywhere,
and paths are relative to WORK so they mean the same thing on both OSes.
"""
import base64, hashlib, json, os, random, shutil, subprocess, sys, time

WORK = os.path.join(os.path.expanduser("~"), "lwetest")
SRV = os.path.join(WORK, "srv")          # server root for the 'tester' user
CLI = os.path.join(WORK, "cli")          # client working dir
CFG = os.path.join(WORK, "srvcfg")       # lsftpd config dir
CDIR = os.path.join(WORK, "clientcfg")   # LWE_SFTP_DIR for clients
WIN = os.name == "nt"


def env():
    e = dict(os.environ, LWE_SFTP_DIR=CDIR, PYTHONIOENCODING="utf-8")
    return e


def tool(name):
    return [sys.executable, "-m", "lwe_sftp.cli", name]


def manifest(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            with open(p, "rb") as fh:
                out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def leftovers(*roots):
    return [os.path.join(d, f) for r in roots for d, _, fs in os.walk(r) for f in fs if f.startswith(".lwe-sftp-")]


def a_reset(_):
    for p in (SRV, CLI):
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p)
    return {"ok": True}


def a_server_start(a):
    os.makedirs(CFG, exist_ok=True)
    os.makedirs(SRV, exist_ok=True)
    ak = [x for k in a["pubkeys"] for x in ("--authorized-key", k)]
    subprocess.run(tool("lsftpd") + ["-c", CFG, "adduser", "tester", "--root", SRV, *ak],
                   check=True, capture_output=True, env=env())
    a_server_stop(a)
    log = open(os.path.join(WORK, "lsftpd.log"), "ab")
    kw = {}
    if WIN:
        kw["creationflags"] = 0x00000008 | 0x00000200 | 0x01000000  # DETACHED | NEW_PGROUP | BREAKAWAY_FROM_JOB
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(tool("lsftpd") + ["-c", CFG, "serve", "-p", str(a["port"]), "-v"],
                         stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env(), **kw)
    with open(os.path.join(WORK, "lsftpd.pid"), "w") as f:
        f.write(str(p.pid))
    time.sleep(2)
    hk = subprocess.run(tool("lsftpd") + ["-c", CFG, "host-key"], capture_output=True, text=True, env=env()).stdout.strip()
    return {"ok": p.poll() is None, "pid": p.pid, "hostkey": hk}


def a_server_stop(_):
    pf = os.path.join(WORK, "lsftpd.pid")
    if os.path.exists(pf):
        pid = int(open(pf).read())
        if WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        os.unlink(pf)
        time.sleep(0.5)
    return {"ok": True}


def a_server_log(a):
    try:
        with open(os.path.join(WORK, "lsftpd.log"), "rb") as f:
            return {"ok": True, "log": f.read().decode("utf-8", "replace")[-a.get("tail", 3000):]}
    except FileNotFoundError:
        return {"ok": True, "log": ""}


def a_client_init(a):
    os.makedirs(CDIR, exist_ok=True)
    from lwe_sftp import keys
    kp = os.path.join(CDIR, "id_ed25519")
    if not os.path.exists(kp):
        keys.generate_private_key(kp)
    pub = keys.public_to_openssh(keys.load_private_key(kp).public_key())
    with open(os.path.join(CDIR, "known_hosts"), "w") as f:
        f.writelines(line + "\n" for line in a.get("known_hosts", []))
    return {"ok": True, "pubkey": pub}


def a_mkdata(a):
    rnd = random.Random(a.get("seed", 1))
    os.makedirs(CLI, exist_ok=True)
    with open(os.path.join(CLI, "big.bin"), "wb") as f:
        left = a.get("big_mb", 8) << 20
        while left:
            n = min(left, 1 << 20)
            f.write(rnd.randbytes(n))
            left -= n
    tree = os.path.join(CLI, "tree")
    shutil.rmtree(tree, ignore_errors=True)
    names = ["plain.txt", "with space.txt", "naïve résumé.txt", "日本語.dat", "empty"]
    for d in ["", "a", "a/b", "a/b/c", "dir with space"]:
        os.makedirs(os.path.join(tree, d), exist_ok=True)
        for i, n in enumerate(names):
            size = 0 if n == "empty" else rnd.choice([1, 100, 65535, 65536, 65537, 300000])
            with open(os.path.join(tree, d, f"{i}-{n}"), "wb") as f:
                f.write(rnd.randbytes(size))
    old = os.path.join(CLI, "old.txt")
    with open(old, "wb") as f:
        f.write(b"preserve me\n")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    return {"ok": True, "manifest": manifest(CLI)}


def a_manifest(a):
    root = os.path.join(WORK, a["root"])
    if not os.path.exists(root):
        return {"ok": True, "manifest": None}
    if os.path.isfile(root):
        with open(root, "rb") as f:
            return {"ok": True, "manifest": {"": hashlib.sha256(f.read()).hexdigest()},
                    "mtime": os.stat(root).st_mtime}
    return {"ok": True, "manifest": manifest(root)}


def a_leftovers(_):
    return {"ok": True, "files": leftovers(SRV, CLI)}


def a_run(a):
    """Run lscp/lsftp with argv a['argv'] (tool name first) in CLI; optional stdin & timeout."""
    argv = tool(a["argv"][0]) + a["argv"][1:]
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, cwd=CLI, input=a.get("stdin", "").encode(), capture_output=True,
                           timeout=a.get("timeout", 600), env=env())
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = "TIMEOUT", e.stdout or b"", e.stderr or b""
    return {"ok": True, "rc": rc, "secs": round(time.monotonic() - t0, 2),
            "out": out.decode("utf-8", "replace")[-2000:], "err": err.decode("utf-8", "replace")[-2000:]}


def a_spawn(a):
    """Start a client in the background via a waiter that records the child's pid and exit code."""
    for f in ("spawn.pid", "spawn.rc", "spawn.log"):
        try:
            os.unlink(os.path.join(WORK, f))
        except FileNotFoundError:
            pass
    waiter = ("import subprocess,sys,json,os\n"
              "a=json.loads(sys.argv[1]); w=a['work']\n"
              "log=open(os.path.join(w,'spawn.log'),'wb')\n"
              "p=subprocess.Popen(a['argv'],cwd=a['cwd'],stdout=log,stderr=log,stdin=subprocess.DEVNULL)\n"
              "open(os.path.join(w,'spawn.pid'),'w').write(str(p.pid))\n"
              "rc=p.wait(); open(os.path.join(w,'spawn.rc'),'w').write(str(rc))\n")
    kw = {"creationflags": 0x00000008 | 0x01000000} if WIN else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-c", waiter, json.dumps({"argv": tool(a["argv"][0]) + a["argv"][1:], "cwd": CLI, "work": WORK})],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env(), **kw)
    for _ in range(100):
        if os.path.exists(os.path.join(WORK, "spawn.pid")):
            break
        time.sleep(0.1)
    return {"ok": True, "pid": int(open(os.path.join(WORK, "spawn.pid")).read())}


def a_proc(a):
    """Status of the spawned client: rc (None while running); kill=True hard-kills it."""
    rcf = os.path.join(WORK, "spawn.rc")
    if a.get("kill") and not os.path.exists(rcf):
        pid = int(open(os.path.join(WORK, "spawn.pid")).read())
        if WIN:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        else:
            os.kill(pid, 9)
        time.sleep(1)
    rc = int(open(rcf).read()) if os.path.exists(rcf) else None
    try:
        log = open(os.path.join(WORK, "spawn.log"), "rb").read().decode("utf-8", "replace")[-1500:]
    except FileNotFoundError:
        log = ""
    return {"ok": True, "rc": rc, "log": log}


def a_server_kill(_):
    """Hard-kill the server (no graceful shutdown), like a crash or power loss on that side."""
    pid = int(open(os.path.join(WORK, "lsftpd.pid")).read())
    if WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        os.kill(pid, 9)
    os.unlink(os.path.join(WORK, "lsftpd.pid"))
    return {"ok": True}


SINK = r"""
import socket, sys, threading
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", int(sys.argv[1]))); s.listen(8)
def h(c):
    n = 0
    while (b := c.recv(1 << 16)):
        n += len(b)
    c.sendall(str(n).encode()); c.close()
while True:
    threading.Thread(target=h, args=(s.accept()[0],), daemon=True).start()
"""


def a_sink_start(a):
    kw = {"creationflags": 0x00000008 | 0x01000000} if WIN else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-c", SINK, str(a["port"])], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    return {"ok": True}


def a_tcpbench(a):
    """Raw TCP upload of a['mb'] MB to the sink: the plain-TCP baseline for the same impaired link."""
    import socket
    buf = os.urandom(1 << 16)
    t0 = time.monotonic()
    c = socket.create_connection((a["host"], a["port"]), timeout=600)
    for _ in range(a["mb"] * 16):
        c.sendall(buf)
    c.shutdown(socket.SHUT_WR)
    got = int(c.recv(64))
    return {"ok": got == a["mb"] << 20, "secs": round(time.monotonic() - t0, 2)}


def a_bg(a):
    """Start a long-running helper script (e.g. winimpair.py) detached, unless already running."""
    pidf = os.path.join(WORK, a["name"] + ".pid")
    if os.path.exists(pidf):
        pid = open(pidf).read().strip()
        if WIN and pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
            return {"ok": True, "pid": int(pid), "already": True}
    kw = {"creationflags": 0x00000008 | 0x01000000} if WIN else {"start_new_session": True}
    log = open(os.path.join(WORK, a["name"] + ".log"), "ab")
    p = subprocess.Popen([sys.executable, a["script"]], stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kw)
    os.makedirs(WORK, exist_ok=True)
    open(pidf, "w").write(str(p.pid))
    time.sleep(2)
    return {"ok": p.poll() is None, "pid": p.pid}


def a_write(a):
    p = os.path.join(WORK, a["path"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(a["text"])
    return {"ok": True}


def a_write_abs(a):
    tmp = a["path"] + ".tmp"
    with open(tmp, "w") as f:
        f.write(a["text"])
    os.replace(tmp, a["path"])
    return {"ok": True}


def a_exists(a):
    return {"ok": True, "exists": {p: os.path.exists(os.path.join(WORK, p)) for p in a["paths"]}}


if __name__ == "__main__":
    req = json.loads(base64.b64decode(sys.argv[1]))
    try:
        res = globals()["a_" + req.pop("action")](req)
    except Exception as e:  # report, don't crash the driver
        import traceback
        res = {"ok": False, "error": repr(e), "tb": traceback.format_exc()[-1500:]}
    sys.stdout.write(json.dumps(res) + "\n")

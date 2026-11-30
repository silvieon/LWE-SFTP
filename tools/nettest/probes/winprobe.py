"""Windows-specific path probes against a Windows lsftpd (loopback, port 4423, isolated dirs)."""
import os, shutil, subprocess, sys, time

BASE = os.path.join(os.path.expanduser("~"), "probe")
JAIL = os.path.join(BASE, "jail")
CFG = os.path.join(BASE, "cfg")
CDIR = os.path.join(BASE, "client")
shutil.rmtree(BASE, ignore_errors=True)
os.makedirs(JAIL); os.makedirs(CDIR)
env = dict(os.environ, LWE_SFTP_DIR=CDIR)

from lwe_sftp import keys
from lwe_sftp.client import Client, RemoteError

kp = os.path.join(CDIR, "id_ed25519")
keys.generate_private_key(kp)
pub = keys.public_to_openssh(keys.load_private_key(kp).public_key())
T = [sys.executable, "-m", "lwe_sftp.cli"]
subprocess.run(T + ["lsftpd", "-c", CFG, "adduser", "tester", "--root", JAIL, "--authorized-key", pub], check=True, env=env, capture_output=True)
srv = subprocess.Popen(T + ["lsftpd", "-c", CFG, "serve", "-l", "127.0.0.1", "-p", "4423"], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)


def show(name, fn):
    try:
        r = fn()
        print(f"{name}: OK {r if r is not None else ''}")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {e}")


try:
    c = Client("127.0.0.1", 4423, "tester", identity=kp, host_key_policy="accept-new").connect()
    with open(os.path.join(BASE, "payload.txt"), "w") as f:
        f.write("escaped!\n")
    # 1. backslash traversal through follow=False ops (put / mkdir / rename)
    show("put ..\\escaped_put.txt", lambda: c.put(os.path.join(BASE, "payload.txt"), "..\\escaped_put.txt"))
    show("put sub/..\\..\\escaped_put2.txt", lambda: c.put(os.path.join(BASE, "payload.txt"), "x/..\\..\\escaped_put2.txt"))
    show("mkdir ..\\escaped_dir", lambda: c.mkdir("..\\escaped_dir"))
    show("put C:x (drive-relative)", lambda: c.put(os.path.join(BASE, "payload.txt"), "C:escaped_drive.txt"))
    # 2. read side (follow=True): should be blocked by realpath + _inside
    show("stat ..\\..\\..\\..\\Windows\\win.ini", lambda: c.stat("..\\..\\..\\..\\Windows\\win.ini")["size"])
    show("stat /C:/Windows/win.ini", lambda: c.stat("/C:/Windows/win.ini")["size"])
    show("listdir ..\\", lambda: [e["name"] for e in c.listdir("..\\")])
    # 3. names Windows can't store / treats specially
    for n in ("con.txt", "a:b.txt", "trail.", "NUL", "q?.txt"):
        show(f"put {n!r}", lambda n=n: c.put(os.path.join(BASE, "payload.txt"), n))
    show("list root", lambda: sorted(e["name"] for e in c.listdir("/")))
    c.close()
    print("outside jail now:", sorted(n for n in os.listdir(BASE)))
finally:
    srv.kill()

# 4. lscp with Windows-style local paths
os.chdir(BASE)
os.makedirs(os.path.join(BASE, "tree", "sub"), exist_ok=True)
open(os.path.join(BASE, "tree", "sub", "f.txt"), "w").write("x")
srv = subprocess.Popen(T + ["lsftpd", "-c", CFG, "serve", "-l", "127.0.0.1", "-p", "4423"], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)
try:
    for argv in (["lscp", "-q", os.path.join(BASE, "payload.txt"), "tester@127.0.0.1:abs.txt"],      # C:\Users\...
                 ["lscp", "-q", "-r", os.path.join(BASE, "tree") + "\\", "tester@127.0.0.1:"],      # trailing backslash
                 ["lscp", "-q", "tester@127.0.0.1:abs.txt", os.path.join(BASE, "back.txt")]):
        p = subprocess.run(T + argv + ["-P", "4423", "--accept-new-host"], env=env, capture_output=True, text=True)
        print(f"{' '.join(argv[1:])[-70:]}: rc={p.returncode} {p.stderr.strip()[-200:]}")
    print("jail:", sorted(os.listdir(JAIL)))
finally:
    srv.kill()

import os, subprocess, sys, time
BASE = os.path.join(os.path.expanduser("~"), "probe"); CDIR = os.path.join(BASE, "client"); CFG = os.path.join(BASE, "cfg")
from lwe_sftp.client import Client
T = [sys.executable, "-m", "lwe_sftp.cli"]
src = os.path.join(BASE, "ro.txt")
open(src, "w").write("v1")
srv = subprocess.Popen(T + ["lsftpd", "-c", CFG, "serve", "-l", "127.0.0.1", "-p", "4423"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)
try:
    c = Client("127.0.0.1", 4423, "tester", identity=os.path.join(CDIR, "id_ed25519"), known_hosts=os.path.join(CDIR, "known_hosts"), host_key_policy="accept-new").connect()
    # a Linux client sending mode 0o444 (e.g. lscp -p of a read-only file) -> what does a Windows server do?
    c.chan.send_msg({"op": "put", "path": "ro.txt", "size": 2, "mode": 0o444}); print("put1 hdr", c.chan.recv_msg())
    c.chan.send_data(b"v1"); c.chan.send_eod(); print("put1", c.chan.recv_msg())
    c.chan.send_msg({"op": "put", "path": "ro.txt", "size": 2, "mode": 0o644}); print("put2 hdr", c.chan.recv_msg())
    c.chan.send_data(b"v2"); c.chan.send_eod(); print("put2 (overwrite read-only)", c.chan.recv_msg())
    # Windows client downloading with -p a file whose remote mode is read-only, twice
    for i in (1, 2):
        try:
            c.get("ro.txt", os.path.join(BASE, "ro_back.txt"), preserve=True); print(f"get -p #{i}: ok")
        except Exception as e:
            print(f"get -p #{i}:", type(e).__name__, e)
    left = [f for f in os.listdir(BASE) + os.listdir(os.path.join(BASE, "jail")) if f.startswith(".lwe-sftp-")]
    print("temp leftovers:", left)
finally:
    srv.kill()

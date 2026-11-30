# nettest: cross-platform, adverse-network test matrix

Runs the **same** `lscp`/`lsftp` command set for every client→server pairing, under a range of
impaired network conditions, and then injects faults mid-transfer.

Pairings: `lin1->lin2`, `lin2->lin1`, `lin1->win`, `win->lin2`, and `win->win` (loopback, clean profile only).

```sh
tools/nettest/setup.sh --win          # build nodes (+ Windows Server 2025 VM via dockurr/windows)
python3 -u tools/nettest/driver.py    # everything (≈1-2 h, dominated by the lossy profiles)
python3 -u tools/nettest/driver.py nowin                      # Linux↔Linux only
python3 -u tools/nettest/driver.py clean wan faults pairs=lin1->win,win->lin2
```
Results go to `results.json` next to the driver.

## How it works

* `agent.py` runs on every node (`docker exec` for Linux, `ssh` for Windows) and runs the tools with
  identical argv. It also creates test data (a large random file, plus a tree with empty files, files at 64 KiB chunk
  boundaries, spaces and non-ASCII names) and SHA-256-verifies every transfer.
* Each pair, for each profile: raw-TCP baseline over the same path; upload/download; `-r` both ways;
  `-p` mtime round trip; full `lsftp -b` vocabulary; batch abort on error; no `.lwe-sftp-*` temp leftovers.
* Faults (each pair): 20 s link outage mid-upload and mid-download (must complete intact); link dead
  for good (client must exit on its own); client killed mid-upload (server cleans up, still serves);
  server killed mid-download (client fails cleanly, leaves no partial file).

### Impairment

The kernel's `sch_netem` isn't always loadable (e.g. after a kernel upgrade without a reboot), so the
impairment runs in userspace:

* **Linux nodes:** `impair/` is a sidecar container sharing the node's network namespace. It queues
  *ingress* from the test subnet through nftables `queue` into `impair.py` (delay, FIFO jitter, random/bursty
  loss, reorder, corruption, token-bucket rate, blackhole). It works on ingress because holding the sender's own skbs
  trips TCP Small Queues and throttles the sender artificially.
* **Windows:** with no `tun` module, dockurr uses passt user-mode networking, which splits each TCP
  connection at the container. So for pairs that include Windows, `winimpair.py` (WinDivert via pydivert)
  impairs inside the guest, in both directions. That way it's the **Windows TCP stack** that copes, and
  each direction is impaired exactly once, the same as Linux↔Linux.

## Probes (`probes/`)

One-off reproductions of the bugs below. Run the `winprobe*.py` scripts in the Windows VM, in order.
`evilsrv.py BASEDIR` runs anywhere.

## Findings (2026-11-30, v0.2.0)

Network robustness: on every Linux↔Linux profile that has finished (clean, wan, lossy, reorder, slow),
all transfers are byte-exact and `lscp` throughput tracks raw TCP over the same impaired path.

Bugs found:

1. **Windows server: root escape.** Ops that resolve only the parent (`put`, `mkdir`, `rename`,
   `remove`, `rmdir`) normalise with `posixpath`, so `..\..\x` passes the `_inside(dirname)` check, and Windows
   then resolves the `..`. An authenticated user can create, delete, or (via `rename` into their root and then `get`)
   read any file the server account can. Reads through `stat`/`list`/`get` are correctly blocked. → `probes/winprobe.py`, `winprobe2.py`
2. **Client trusts server-supplied names** in `get_tree` (`lscp -r host:d x`, `get -r`). A malicious or
   compromised server can return `../../X` and write outside the target directory, on every OS
   (cf. OpenSSH CVE-2019-6111). → `probes/evilsrv.py`
3. **`lscp` on Windows can't take absolute local paths.** `_parse_spec("C:\\f")` treats `C` as a host
   ("remote-to-remote copies are not supported"). A trailing `\` isn't stripped either (`rstrip("/")`).
4. **`lscp f host:missing/`** (the directory doesn't exist) creates a *file* named `missing` and exits 0.
   `_rjoin` drops the trailing slash; scp fails instead.
5. **Read-only modes on Windows:** a file uploaded with `-p` mode 0o444 to a Windows server can't be
   overwritten afterwards ("Access is denied"). A Windows client doing `get -p` of a read-only file twice fails, and
   leaves a `.lwe-sftp-*` temp file behind, because the temp file is chmod'd read-only before the rename and so
   the cleanup `unlink` fails. → `probes/winprobe3.py`

Suspected, being checked by the `faults` phase: after connecting, the client calls `settimeout(None)` and sets
no TCP keepalive, so a silently dead link may hang `lscp` indefinitely. The server side waits `IDLE_TIMEOUT`
(1 h).

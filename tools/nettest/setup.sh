#!/usr/bin/env bash
# Build the test network: 2 Linux nodes + impairment sidecars, and (optionally) a Windows Server 2025 VM.
#   tools/nettest/setup.sh          # Linux nodes only
#   tools/nettest/setup.sh --win    # also create the Windows VM (downloads ~6 GB from Microsoft; ~30 min first time)
# Re-runnable. Needs docker; the Windows VM needs /dev/kvm.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
VMDIR="${LWE_VMDIR:-$HOME/VMs/lwe-win2025}"
BUILD="$(mktemp -d)"; trap 'rm -r -- "$BUILD"' EXIT

docker network inspect lwenet >/dev/null 2>&1 || docker network create --subnet 172.30.0.0/24 lwenet >/dev/null

# Linux nodes run the wheel built from this checkout
python3 -m pip wheel -q --no-deps -w "$BUILD" "$REPO"
cp "$HERE/Dockerfile.linux" "$BUILD/Dockerfile"
docker build -q -t lwe-linux "$BUILD" >/dev/null
docker build -q -t lwe-impair "$HERE/impair" >/dev/null

sidecar() {  # impairment sidecar sharing node $1's network namespace
    docker rm -f "imp-$1" >/dev/null 2>&1 || true
    docker run -d --name "imp-$1" --network "container:lwe-$1" --cap-add NET_ADMIN --cap-add NET_RAW \
        -v "$HERE/impair:/impair:ro" lwe-impair /impair/start.sh >/dev/null
}
for n in 1 2; do
    docker rm -f "lwe-lin$n" >/dev/null 2>&1 || true
    docker run -d --name "lwe-lin$n" --hostname "lin$n" --network lwenet --ip "172.30.0.2$n" --cap-add NET_ADMIN lwe-linux >/dev/null
    sidecar "lin$n"
done
echo "linux nodes: lwe-lin1 (172.30.0.21), lwe-lin2 (172.30.0.22)"

[[ "${1:-}" == "--win" ]] || exit 0

mkdir -p "$VMDIR/storage" "$VMDIR/oem" "$VMDIR/shared/wheels"
[[ -f "$VMDIR/testkey" ]] || ssh-keygen -q -t ed25519 -N '' -f "$VMDIR/testkey" -C lwe-nettest
cp "$VMDIR/testkey.pub" "$VMDIR/oem/admin_key.pub"
cp "$HERE/windows/install.bat" "$VMDIR/oem/"
if ! docker inspect lwe-win >/dev/null 2>&1; then
    # USER_PORTS: without the tun module dockurr falls back to passt user-mode networking and only forwards these
    docker run -d --name lwe-win --network lwenet --ip 172.30.0.10 \
      -e VERSION=2025 -e RAM_SIZE=6G -e CPU_CORES=4 -e DISK_SIZE=48G -e USERNAME=tester -e PASSWORD=lwe-test-pw \
      -e USER_PORTS="22,4422,4430" --device /dev/kvm --cap-add NET_ADMIN -p 127.0.0.1:8006:8006 \
      -v "$VMDIR/storage:/storage" -v "$VMDIR/oem:/oem" -v "$VMDIR/shared:/shared" \
      --stop-timeout 120 dockurr/windows >/dev/null
fi
sidecar win
O=(-q -i "$VMDIR/testkey" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10)
echo "waiting for the Windows VM's sshd (first install takes a while; watch http://127.0.0.1:8006)"
until ssh "${O[@]}" tester@172.30.0.10 'python --version' 2>/dev/null; do sleep 30; done
# install this checkout + pydivert (WinDivert, for in-guest impairment) from wheels fetched on the host
python3 -m pip download -q -d "$VMDIR/shared/wheels" --platform win_amd64 --python-version 3.13 --only-binary=:all: \
    'numpy>=1.24' 'cryptography>=50' pydivert
cp "$BUILD"/*.whl "$VMDIR/shared/wheels/"
ssh "${O[@]}" tester@172.30.0.10 'New-Item -ItemType Directory -Force wheels | Out-Null'
scp "${O[@]}" "$VMDIR"/shared/wheels/*.whl tester@172.30.0.10:wheels/
ssh "${O[@]}" tester@172.30.0.10 'python -m pip install -q --force-reinstall --no-deps --no-index --find-links wheels lwe-sftp; python -m pip install -q --no-index --find-links wheels lwe-sftp pydivert; python -m lwe_sftp.cli lsftpd --version'
echo "windows node: lwe-win (172.30.0.10)"

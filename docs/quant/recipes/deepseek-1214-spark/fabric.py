"""Resolve the IPv4 RoCE v2 GID for this physical port, not a link-local GID."""

import json
import subprocess
import sys
from ipaddress import IPv6Address
from pathlib import Path


def address(nic, hca):
    (link,) = json.loads(subprocess.check_output(["ip", "-j", "-4", "addr", "show", "dev", nic]))
    if link["operstate"] != "UP":
        raise ValueError(f"{nic} is down")
    (ip,) = [a["local"] for a in link["addr_info"] if a["scope"] == "global"]
    port = Path("/sys/class/infiniband") / hca / "ports/1"
    for path in sorted((port / "gids").iterdir(), key=lambda p: int(p.name)):
        if str(IPv6Address(path.read_text().strip()).ipv4_mapped) != ip:
            continue
        attrs = port / "gid_attrs"
        if (attrs / "types" / path.name).read_text().strip() == "RoCE v2" and (
            attrs / "ndevs" / path.name
        ).read_text().strip() == nic:
            return ip, int(path.name)
    raise ValueError(f"No RoCE v2 IPv4 GID for {nic} {ip} on {hca} port 1")


def ports():
    """List port-1 devices with an active IPv4 RoCE v2 GID."""
    result = {}
    for device in sorted(Path("/sys/class/infiniband").glob("*")):
        attrs = device / "ports/1/gid_attrs/ndevs"
        for path in attrs.glob("*"):
            try:
                # Unused GID slots exist in sysfs but return EINVAL on read.
                nic = path.read_text().strip()
                ip, gid = address(nic, device.name)
            except (OSError, ValueError, subprocess.CalledProcessError):
                continue
            result[device.name] = {"nic": nic, "ip": ip, "gid": gid}
            break
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        print(json.dumps(ports()))
    else:
        print(*address(*sys.argv[1:]))

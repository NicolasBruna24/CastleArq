"""Exercise up to two prepared local GGUF registrations, once each, on one Core."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def call(base, path, method="GET", payload=None, timeout=20):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(base + path, data, {"Content-Type": "application/json"}, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def require_free_port(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="candidate root containing the copied campaign ModelStore")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--server-sha256", required=True)
    parser.add_argument("--plugin-sha256", required=True)
    parser.add_argument("--icd", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--pci", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    evidence = root / "evidence"
    marker = evidence / "campaign-started"
    if marker.exists():
        raise RuntimeError("The single campaign has already started")
    manifest = json.loads((evidence / "real-preflight-files.json").read_text())
    assert 1 <= len(manifest) <= 2 and all(row["chat_template"] for row in manifest)
    assert digest(args.server) == args.server_sha256
    assert digest(args.server.with_name("libggml-vulkan.so")) == args.plugin_sha256
    assert args.icd.is_file()
    for port in (18090, 8080):
        require_free_port(port)
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = path.read_text().strip()
        except OSError:
            continue
        if name.startswith(("llama-server", "llama-cli")):
            raise RuntimeError(f"Incompatible process still running: {path.parent.name}")
    ram_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
    assert ram_kib >= 4 * 1024**2
    campaign = root / "campaign"
    env = dict(os.environ, XDG_CONFIG_HOME=str(campaign / "config"), XDG_DATA_HOME=str(campaign / "data"),
               XDG_CACHE_HOME=str(campaign / "cache"), XDG_STATE_HOME=str(campaign / "state"),
               CASTLEARQ_IDENTITY_REGISTRY_ROOT=str(campaign / "identity"),
               CASTLEARQ_ACQUISITION_BINDINGS_ROOT=str(campaign / "bindings"),
               CASTLEARQ_ADMITTED_MODELS_ROOT=str(campaign / "descriptions"))
    for name in ("PYTHONPATH", "PYTHONHOME", "CASTLEARQ_MODEL_STORE", "CASTLEARQ_CHAT_CONTEXT_MAX"):
        env.pop(name, None)
    command = [sys.executable, "-B", "-m", "castlearq.main"]
    native = subprocess.check_output([*command, "detect", "--json"], env=env, timeout=20)
    (evidence / "real-hardware.json").write_bytes(native)
    gpus = json.loads(native)["payload"]["gpus"]
    gpu = next(row for row in gpus if row["pci_address"]["value"] == args.pci)
    assert gpu["vram_available_bytes"]["value"] >= 4 * 2**30
    command += [
        "serve", "--host", "127.0.0.1", "--port", "18090", "--model-store", str(campaign / "models"),
        "--llama-server", str(args.server), "--llama-server-sha256", args.server_sha256,
        "--observed-vulkan-chat", "--observed-vulkan", args.device, args.pci, str(args.icd), args.plugin_sha256,
    ]
    report = {"command": command, "available_ram_bytes": ram_kib * 1024, "models": []}
    base = "http://127.0.0.1:18090"
    with (evidence / "real-core.log").open("w") as log:
        core = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            while True:
                assert core.poll() is None and time.monotonic() < deadline, "Core startup failed"
                try:
                    status, health = call(base, "/health", timeout=0.5)
                    if status == 200:
                        report["health"] = health
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.15)
            status, inventory = call(base, "/v1/artifacts")
            assert status == 200
            write(evidence / "real-inventory.json", inventory)
            offers = {(row["model_id"], row["artifact_id"], row["content_id"]): row.get("gguf_chat")
                      for row in inventory["artifacts"]}
            for row in manifest:
                offer = offers[(row["model_id"], row["artifact_id"], row["content_id"])]
                assert offer["status"] == "evaluation_pending" and offer["device"]["identifier"] == args.device
            marker.touch(exist_ok=False)
            for row in manifest:
                selected = {key: row[key] for key in ("model_id", "artifact_id", "content_id")}
                offer = offers[tuple(selected.values())]
                size = min(row["model_context"], 4096)
                selected.update(mode=offer["mode"], device=args.device, context_size=size,
                                device_fingerprint=offer["device"]["device_fingerprint"])
                entry = {"selection": selected}
                report["models"].append(entry)
                status, session = call(base, "/v1/chat/sessions", "POST", selected, timeout=110)
                entry["open"] = {"status": status, "response": session}
                assert status == 201, session
                address = "/v1/chat/sessions/" + session["session_id"]
                try:
                    assert session["admission"]["verdict"] in ("compatible", "compatible_with_conditions")
                    assert session["context_size"] == size
                    assert session["execution_evidence"]["device"]["identifier"] == args.device
                    assert session["execution_evidence"]["physical_identity"]["pci_bdf"] == args.pci
                    status, turn = call(base, address + "/turns", "POST",
                                        {"prompt": "Reply with only the word CASTILLO.", "max_tokens": 32}, timeout=105)
                    entry["turn"] = {"status": status, "response": turn}
                    assert status == 200 and turn["turn_count"] == 1 and turn["response"].strip(), turn
                finally:
                    status, _ = call(base, address, "DELETE", timeout=18)
                    entry["close"] = status
                    assert status == 204, status
        except BaseException as error:
            report["failure"] = str(error)
            raise
        finally:
            if core.poll() is None:
                core.send_signal(signal.SIGINT)
                try:
                    core.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    core.kill()
                    core.wait(timeout=10)
                    report["forced_shutdown"] = True
            report["core_exit"] = core.returncode
            log.flush()
            text = (evidence / "real-core.log").read_text()
            report["runtime_pids"] = pids = re.findall(r"Observed GGUF chat load pid=(\d+)", text)
            report["runtime_exited"] = all(not Path(f"/proc/{pid}").exists() for pid in pids)
            report["submissions"] = re.findall(r"Vulkan generation submission pid=(\d+)", text)
            write(evidence / "real-campaign.json", report)
    assert report["core_exit"] == 0 and report["runtime_exited"]
    assert len(pids) == len(manifest) and pids == report["submissions"]


if __name__ == "__main__":
    main()

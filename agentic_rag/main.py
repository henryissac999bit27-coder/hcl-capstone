import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading

TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
IGNORED_TRYCLOUDFLARE_HOSTS = {"api.trycloudflare.com"}


def find_cloudflared() -> str | None:
    """Locate cloudflared executable on PATH or common Windows install paths."""
    found = shutil.which("cloudflared")
    if found:
        return found

    local_app = os.getenv("LOCALAPPDATA", "")
    candidates = [
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
    ]
    if local_app:
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / "cloudflared.exe")

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def extract_trycloudflare_url(text: str) -> str | None:
    """Extract a Cloudflare Quick Tunnel public HTTPS URL from cloudflared logs."""
    for match in TRYCLOUDFLARE_RE.finditer(text or ""):
        url = match.group(0)
        host = url.removeprefix("https://").lower()
        if host in IGNORED_TRYCLOUDFLARE_HOSTS:
            continue
        return url
    return None


def start_cloudflared_tunnel(port: int):
    binary = find_cloudflared()
    if not binary:
        print(
            "\n[Cloudflare] 'cloudflared' is not installed yet.\n"
            "Install it once in PowerShell:\n"
            "  winget install --id Cloudflare.cloudflared -e --accept-package-agreements --accept-source-agreements\n"
            "Then run again: .\\.venv\\Scripts\\python.exe main.py --tunnel\n"
        )
        return None

    tunnel_token = (os.getenv("CLOUDFLARE_TUNNEL_TOKEN") or "").strip()
    cmd = (
        [binary, "tunnel", "run", "--token", tunnel_token]
        if tunnel_token
        else [binary, "tunnel", "--url", f"http://127.0.0.1:{port}"]
    )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    def watch_logs():
        announced = False
        reported_error = False
        recent_lines: list[str] = []
        if proc.stdout is None:
            return
        for line in proc.stdout:
            stripped = line.strip()
            if stripped:
                recent_lines.append(stripped)
                if len(recent_lines) > 10:
                    recent_lines.pop(0)
            url = extract_trycloudflare_url(line)
            if url and not announced:
                announced = True
                print("\n" + "=" * 60, flush=True)
                print("  AI-Pedia Cloudflare Public URL:", flush=True)
                print(f"  {url}", flush=True)
                print("  Share this link with your friend (keep window open).", flush=True)
                print("=" * 60 + "\n", flush=True)
            elif not announced and stripped and ("failed" in stripped.lower() or " ERR " in stripped):
                reported_error = True
                print(f"[Cloudflare] {stripped}", flush=True)
        if not announced and not tunnel_token:
            print("\n[Cloudflare] Failed to obtain a Quick Tunnel URL.", flush=True)
            if not reported_error:
                for line in recent_lines[-3:]:
                    print(f"[Cloudflare] {line}", flush=True)
            print(
                "[Cloudflare] This network reset the connection to api.trycloudflare.com:443. "
                "Use a mobile hotspot/VPN, or set CLOUDFLARE_TUNNEL_TOKEN for a named tunnel.\n",
                flush=True,
            )

    threading.Thread(target=watch_logs, daemon=True).start()
    return proc


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the AI-Pedia web server.")
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Also launch a Cloudflare Quick Tunnel and print the public HTTPS URL.",
    )
    args = parser.parse_args()

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload_enabled = os.getenv("UVICORN_RELOAD", "false").lower() == "true"
    use_tunnel = args.tunnel or os.getenv("AI_PEDIA_TUNNEL", "0") == "1"

    tunnel_proc = start_cloudflared_tunnel(port) if use_tunnel else None
    try:
        uvicorn.run("api:app", host=host, port=port, reload=reload_enabled)
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel_proc.kill()


if __name__ == "__main__":
    main()

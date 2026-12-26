"""Store the Sarvam key in .env on this machine. The input is not shown."""
import getpass
import os
import subprocess
from pathlib import Path

env = Path(__file__).resolve().parent.parent / ".env"
key = getpass.getpass("Paste your Sarvam API key (it stays hidden), then Enter: ").strip()
if not key or any(c.isspace() for c in key):
    raise SystemExit("That does not look like a key. Nothing was saved.")
kept = [line for line in (env.read_text(encoding="utf-8").splitlines()
                          if env.exists() else [])
        if not line.startswith("SARVAM_API_KEY=")]
# Readable by this user only, and that before the key is in it.
os.close(os.open(env, os.O_WRONLY | os.O_CREAT, 0o600))
if os.name == "nt":     # chmod does not restrict reading on Windows
    subprocess.run(["icacls", str(env), "/inheritance:r", "/grant:r",
                    f"{os.environ['USERNAME']}:F"], check=True,
                   stdout=subprocess.DEVNULL)
else:
    os.chmod(env, 0o600)
env.write_text("\n".join([f"SARVAM_API_KEY={key}", *kept]) + "\n", encoding="utf-8")
print(f"Saved to .env ({len(key)} characters).")

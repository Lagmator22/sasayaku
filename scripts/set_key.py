"""Store the Sarvam key in .env on this machine. The input is not shown."""
import getpass
from pathlib import Path

env = Path(__file__).resolve().parent.parent / ".env"
key = getpass.getpass("Paste your Sarvam API key (it stays hidden), then Enter: ").strip()
if not key or any(c.isspace() for c in key):
    raise SystemExit("That does not look like a key. Nothing was saved.")
kept = [line for line in (env.read_text(encoding="utf-8").splitlines()
                          if env.exists() else [])
        if not line.startswith("SARVAM_API_KEY=")]
env.write_text("\n".join([f"SARVAM_API_KEY={key}", *kept]) + "\n", encoding="utf-8")
print(f"Saved to .env ({len(key)} characters).")

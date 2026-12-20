"""Create local development tokens once without displaying their contents."""
import os
from pathlib import Path
import secrets


if __name__ == "__main__":
    directory = Path("private/secrets")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("routing", "metrics"):
        try:
            fd = os.open(directory / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(secrets.token_urlsafe(40))

"""Give the two-step sign-in key to the server's user with mode 0600, as root, before the server starts
(docker-entrypoint.sh). The server refuses a key that isn't its user's with mode 0600, and a key restored onto a data
folder mounted from Windows shows up as root's with mode 777.

The key is opened without following a symbolic link and changed through that descriptor, and only a regular file
with one link is changed: a link planted at the key's path can't hand the server's user another file. The path is the
server's own (src.config, OS_AUTH_KEY_PATH). Nothing here stops the container from starting.

    python -m src.auth.keyfix
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

SERVER_USER = "openspeech"


def fix_key_file(path: Path, uid: int, gid: int) -> str:
    """Make the key at ``path`` owned by ``uid``:``gid`` with mode 0600; what was done, or '' for no key."""
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            return f"[entrypoint] Left the two-step key alone: {path} is a symbolic link"
        # O_NONBLOCK: a named pipe at the path opens at once (and is refused as not a regular file) instead of
        # waiting for a writer that never comes.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return ""
    except OSError as exc:  # ELOOP: a link put there meanwhile
        return f"[entrypoint] Left the two-step key alone: can't open {path} ({exc.strerror or exc})"
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode):
            return f"[entrypoint] Left the two-step key alone: {path} isn't a regular file"
        if found.st_nlink != 1:
            return f"[entrypoint] Left the two-step key alone: {path} has {found.st_nlink} hard links"
        if (found.st_uid, found.st_gid, stat.S_IMODE(found.st_mode)) == (uid, gid, 0o600):
            return ""
        os.fchown(fd, uid, gid)
        os.fchmod(fd, 0o600)
        return (f"[entrypoint] Fixing ownership: {path} (was uid {found.st_uid}, mode "
                f"{stat.S_IMODE(found.st_mode):o})")
    except OSError as exc:
        return f"[entrypoint] Couldn't fix the two-step key {path}: {exc.strerror or exc}"
    finally:
        os.close(fd)


def key_path() -> Path:
    """Where the server reads the key: its own setting."""
    from src.config import Settings

    return Path(Settings().auth_key_path)


def main() -> int:
    try:
        import pwd

        account = pwd.getpwnam(SERVER_USER)
        said = fix_key_file(key_path(), account.pw_uid, account.pw_gid)
    except Exception as exc:  # never keep the server from starting
        said = f"[entrypoint] Didn't check the two-step key: {exc}"
    if said:
        print(said, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Manage accounts from the server's shell; the password is asked for, never taken from the command line.

    python -m src.auth create-admin [--username NAME]
    python -m src.auth reset-password NAME
"""

from __future__ import annotations

import argparse
import getpass
import sys
import time

from src.auth import core as accounts
from src.auth import passwords
from src.auth.store import get_store
from src.config import settings


def _ask_password(username: str) -> str:
    for _ in range(3):
        password = getpass.getpass("New password: ")
        problem = passwords.check_new_password(password, username)
        if problem:
            print(problem, file=sys.stderr)
            continue
        if getpass.getpass("Repeat it: ") != password:
            print("The two passwords differ.", file=sys.stderr)
            continue
        return password
    raise SystemExit("No password set.")


def create_admin(username: str) -> int:
    problem = accounts.check_username(username)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    store = get_store(settings.auth_db_path)
    if store.find_user(username) is not None:
        print(f"There is already a user named {username}: use reset-password {username}.", file=sys.stderr)
        return 1
    password = _ask_password(username)
    store.create_user(username, passwords.hash_password(password), "admin", now=time.time())
    store.record_event("user_created", now=time.time(), username_tried=username, ip="cli")
    print(f"Created the admin {username} in {store.path}.")
    # The first start's admin/admin, never signed in with a new password, is no longer needed: it can't be guessed now.
    for user in store.list_users():
        if user["default_password"] and not user["disabled"]:
            store.update_user(user["id"], disabled=1)
            store.delete_sessions_for(user["id"])
            store.delete_devices_for(user["id"])
            print(f"Disabled {user['username']}, which still had the default password.")
    return 0


def reset_password(username: str) -> int:
    store = get_store(settings.auth_db_path)
    user = store.find_user(username)
    if user is None:
        print(f"There is no user named {username}.", file=sys.stderr)
        return 1
    password = _ask_password(user["username"])
    store.update_user(user["id"], password_hash=passwords.hash_password(password), must_change_password=0,
                      default_password=0, password_changed_at=time.time())
    store.delete_sessions_for(user["id"])
    store.delete_devices_for(user["id"])
    revoked = store.delete_tokens_for(user["id"])
    store.record_event("password_reset", now=time.time(), user_id=user["id"], username_tried=username, ip="cli")
    tokens = "1 API token" if revoked == 1 else f"{revoked} API tokens"
    print(f"Set a new password for {user['username']}, signed it out everywhere, forgot its known devices and "
          f"revoked {tokens}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.auth", description="Manage Open Speech accounts.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-admin", help="create an admin account")
    create.add_argument("--username", default="")
    reset = commands.add_parser("reset-password", help="set a new password for an account")
    reset.add_argument("username")
    args = parser.parse_args(argv)
    if args.command == "create-admin":
        return create_admin(args.username.strip() or input("User name: ").strip())
    return reset_password(args.username.strip())


if __name__ == "__main__":
    sys.exit(main())

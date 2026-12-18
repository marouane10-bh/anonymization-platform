"""Administration commands: python -m app.manage --help"""

import argparse
import getpass
import os
import sys

from app.api.auth import MIN_PASSWORD_LENGTH, hash_password
from app.api.schemas import NewUser
from app.core.config import Settings
from app.database.models import Role
from app.main import open_repository
from app.security.encryption import generate_key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.manage", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-user", help="add an account; asks for the password")
    create.add_argument("username")
    create.add_argument("--role", type=Role, choices=list(Role), default=Role.USER)
    commands.add_parser("generate-key", help="print a value for ANON_STORAGE_KEY")
    args = parser.parse_args(argv)

    if args.command == "generate-key":
        print(generate_key())
        return 0
    # The variable serves automated deployments; an argument would be visible to other users.
    password = os.environ.get("ANON_NEW_PASSWORD") or getpass.getpass("Password: ")
    try:
        user = NewUser(username=args.username, password=password, role=args.role)
    except ValueError:
        print(
            f"Use a password of at least {MIN_PASSWORD_LENGTH} characters, and a user name of "
            "3 to 64 letters, digits, dots, dashes or underscores.",
            file=sys.stderr,
        )
        return 1
    repository = open_repository(Settings())
    added = repository.add_user(user.username, hash_password(user.password), user.role)
    repository.close()
    if added is None:
        print("This user name is taken.", file=sys.stderr)
        return 1
    print(f"Created {user.role} account.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

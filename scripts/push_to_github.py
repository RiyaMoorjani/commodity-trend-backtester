"""Helper script to push the local repository to GitHub using Dulwich.

Usage:
------
python scripts/push_to_github.py --token <YOUR_GITHUB_PERSONAL_ACCESS_TOKEN>

Or run interactively:
python scripts/push_to_github.py
"""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
from dulwich import client, porcelain, repo


def push_to_github(
    repo_path: Path = Path("."),
    remote_url: str = "https://github.com/RiyaMoorjani/commodity-trend-backtester.git",
    token: str | None = None,
) -> None:
    """Push local main branch to remote GitHub repository."""
    r = repo.Repo(str(repo_path))

    if not token:
        print("\nTo push to https://github.com/RiyaMoorjani/commodity-trend-backtester:")
        print("1. Create a Personal Access Token (classic or fine-grained with 'repo' scope):")
        print("   https://github.com/settings/tokens")
        token = getpass.getpass("Enter your GitHub Personal Access Token (input hidden): ").strip()

    if not token:
        print("Error: No token provided. Push aborted.")
        return

    # Authenticate URL with username and token
    auth_url = remote_url.replace("https://", f"https://RiyaMoorjani:{token}@")

    print(f"\nPushing 'main' branch to {remote_url}...")
    try:
        porcelain.push(r, auth_url, refspecs=[b"refs/heads/main:refs/heads/main"])
        print("\n[SUCCESS] Repository successfully pushed to GitHub!")
        print("View live project at: https://github.com/RiyaMoorjani/commodity-trend-backtester")
    except Exception as e:
        print(f"\nPush failed: {e}")
        print("\nMake sure you have created the empty repository on GitHub first:")
        print("1. Go to: https://github.com/new")
        print("2. Repository name: commodity-trend-backtester")
        print("3. Leave 'Initialize with README' unchecked")
        print("4. Click 'Create repository', then run this script again.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push to GitHub")
    parser.add_argument("--token", help="GitHub Personal Access Token")
    parser.add_argument("--repo-url", default="https://github.com/RiyaMoorjani/commodity-trend-backtester.git")
    args = parser.parse_args()

    push_to_github(remote_url=args.repo_url, token=args.token)

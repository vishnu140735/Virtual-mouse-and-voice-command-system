"""Non-intrusive GitHub Releases update checker (never auto-updates without consent)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Optional, Tuple
import urllib.request

from utils.logger import get_logger
from version import __version__

logger = get_logger(__name__)

_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


@dataclass
class UpdateInfo:
    """Result of checking for a newer application release."""

    update_available: bool
    current_version: str
    latest_version: str
    release_url: str = ""


def parse_semver(version_str: str) -> Tuple[int, int, int]:
    """Parse a semantic version string such as 'v1.0.0' or '0.1.0'."""
    match = _SEMVER_RE.search(version_str.strip())
    if not match:
        return (0, 0, 0)
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True if latest semantic version is strictly greater than current."""
    return parse_semver(latest) > parse_semver(current)


def check_for_updates(
    github_repo: str = "",
    endpoint_url: Optional[str] = None,
    current_version: str = __version__,
    timeout_sec: float = 3.0,
) -> UpdateInfo:
    """Check GitHub Releases (or custom JSON endpoint) for a newer version.

    Does NOT download or install updates automatically.
    """
    url = endpoint_url or (
        f"https://api.github.com/repos/{github_repo.strip()}/releases/latest"
        if github_repo.strip()
        else ""
    )
    if not url:
        return UpdateInfo(
            update_available=False,
            current_version=current_version,
            latest_version=current_version,
        )

    try:
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "VirtualMouse-Updater"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latest_tag = str(payload.get("tag_name") or payload.get("version") or "").strip()
        release_url = str(payload.get("html_url") or "")
        if not latest_tag:
            return UpdateInfo(False, current_version, current_version, release_url)

        newer = is_newer_version(latest_tag, current_version)
        if newer:
            logger.info(
                "Update available: v%s -> %s (%s). Visit release page to update.",
                current_version,
                latest_tag,
                release_url,
            )
        return UpdateInfo(
            update_available=newer,
            current_version=current_version,
            latest_version=latest_tag.lstrip("v"),
            release_url=release_url,
        )
    except Exception as exc:
        logger.debug("Startup update check skipped (%s).", exc)
        return UpdateInfo(
            update_available=False,
            current_version=current_version,
            latest_version=current_version,
        )

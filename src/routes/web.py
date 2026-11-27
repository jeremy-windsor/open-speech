"""Web UI routes."""

from __future__ import annotations

import functools
import hashlib
import mimetypes
import os
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

# Browsers re-check the page and its scripts on every load (a cheap 304 when nothing changed), so
# after a deploy Safari never keeps running the previous page or its modules from its cache.
REVALIDATE = {"Cache-Control": "no-cache"}

# The host's MIME table decides these otherwise (the Windows registry, Linux /etc/mime.types), and a
# browser refuses an ES module served as text/plain.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("font/woff2", ".woff2")


class RevalidatingStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(REVALIDATE)
        return response


@functools.lru_cache(maxsize=8)
def _files_hash(static_dir: Path) -> str:
    """A short hash of every file under the static folder (paths and contents), computed once per folder."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(static_dir).rglob("*") if p.is_file()):
        digest.update(path.relative_to(static_dir).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def asset_version(static_dir: Path) -> str:
    """The build's revision, else a hash of the static files: part of the scripts' URLs, so each release loads its
    own, and a restart of the same files keeps the same URLs."""
    revision = os.getenv("OS_BUILD_REVISION", "")
    if revision and revision != "unknown" and revision.isalnum():
        return revision
    return _files_hash(Path(static_dir))


def create_router(*, static_dir: Path) -> APIRouter:
    """Include it before the /static mount: its /static/v/... route must match first."""
    router = APIRouter()
    files = RevalidatingStaticFiles(directory=str(static_dir))
    version = asset_version(static_dir)

    @router.get("/web", response_class=HTMLResponse)
    async def web_ui():
        index = static_dir / "index.html"
        if index.exists():
            # iOS Safari runs module scripts it has cached without asking again, no-cache or not; a new URL per
            # release makes it load them. Their relative imports keep the prefix.
            html = index.read_text(encoding="utf-8").replace('"/static/js/', f'"/static/v/{version}/js/')
            return HTMLResponse(html, headers=REVALIDATE)
        return HTMLResponse("<h1>Web UI not found</h1>", status_code=404)

    @router.api_route("/static/v/{release}/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def versioned_static(release: str, path: str, request: Request):
        # Only this release's files: a page still on an older release gets a 404 for a module it has not loaded
        # yet (the page then offers Reload), never a newer module next to the older ones it holds.
        if release != version:
            return Response(status_code=404, headers=REVALIDATE)
        return await files.get_response(path, request.scope)

    @router.get("/favicon.ico")
    async def favicon():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="7" fill="#111827"/>'
            '<path d="M7 16c0-3 2-6 5-6 4 0 4 5 6 5s2-5 5-5c3 0 5 3 5 6s-2 6-5 6c-4 0-4-5-6-5s-2 5-5 5c-3 0-5-3-5-6z" '
            'fill="none" stroke="#8b5cf6" stroke-width="2" stroke-linecap="round"/>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    return router

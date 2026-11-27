"""Server settings an admin changes in the web app: the HTTPS certificate (src/tls.py)."""

from __future__ import annotations

import asyncio
from typing import Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src import tls

TOO_LARGE = f"The file is too large. Max: {tls.MAX_PEM_BYTES // 1024} KB"
_PEM_PART = {"type": "string", "format": "binary"}
PUT_BODY = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["certificate", "private_key"],
    "properties": {"certificate": _PEM_PART, "private_key": _PEM_PART}}}}}}


def _fail(status: int, message: str, code: str, param: str | None = None) -> JSONResponse:
    error = {"message": message, "code": code}
    if param:
        error["param"] = param
    return JSONResponse(status_code=status, content={"error": error})


def _host(request: Request) -> str:
    """The name or address the page asked for, without its port."""
    host = request.headers.get("host", "")
    if host.startswith("["):
        return host[1:].partition("]")[0]
    return host.rpartition(":")[0] if host.count(":") == 1 else host


def create_router(*, get_settings: Callable) -> APIRouter:
    router = APIRouter()

    def view(request: Request, applied: bool | None = None) -> dict:
        answer = tls.status(get_settings(), host=_host(request))
        if applied is not None:
            answer["applied"] = applied
        return answer

    @router.get("/api/server/certificate")
    def get_certificate(request: Request):
        """The HTTPS certificate in use (``source``: generated, uploaded, env or off) and whether it can be changed
        here (``can_change``, with ``reason`` when not)."""
        return view(request)

    @router.put("/api/server/certificate", openapi_extra=PUT_BODY)
    async def put_certificate(request: Request):
        """Serve an uploaded certificate (PEM, with its chain) and its private key (PEM, no passphrase), each a
        multipart file or text field. New connections get it at once (``applied``); the key is never returned."""
        # The form is read here, not declared: a declared field that fails validation is echoed in the error.
        form = await request.form()
        pems = {}
        for param in ("certificate", "private_key"):
            part = form.get(param)
            if part is None:
                return _fail(422, "Choose the file.", "certificate_invalid", param)
            pems[param] = part.encode() if isinstance(part, str) else await part.read(tls.MAX_PEM_BYTES + 1)
            if len(pems[param]) > tls.MAX_PEM_BYTES:
                return _fail(422, TOO_LARGE, "certificate_invalid", param)
        try:
            applied = await asyncio.to_thread(tls.install, get_settings(), pems["certificate"], pems["private_key"])
        except tls.CertificateProblem as exc:
            return _fail(422, str(exc), "certificate_invalid", exc.param)
        except PermissionError as exc:
            return _fail(409, str(exc), "certificate_locked")
        except OSError:
            return _fail(500, "The server couldn't save the certificate.", "certificate_not_saved")
        return view(request, applied)

    @router.delete("/api/server/certificate")
    async def delete_certificate(request: Request):
        """Forget the uploaded certificate and serve the self-signed one again."""
        try:
            applied = await asyncio.to_thread(tls.remove, get_settings())
        except PermissionError as exc:
            return _fail(409, str(exc), "certificate_locked")
        except (OSError, RuntimeError):
            return _fail(500, "The server couldn't make a self-signed certificate.", "certificate_not_saved")
        return view(request, applied)

    return router

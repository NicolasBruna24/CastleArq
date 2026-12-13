# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Outbound policy for anonymous Hugging Face requests."""

from urllib.error import URLError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_HUB = "huggingface.co"
# Hugging Face Hub public storage destinations. Enumerate exact hostnames so
# arbitrary subdomains, user information and non-HTTPS targets are refused.
_DOWNLOAD_HOSTS = frozenset({
    _HUB,
    "cas-bridge.xethub.hf.co",
    "cas-server.xethub.hf.co",
    "cas-server.xethub-eu.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-eu-1.hf.co",
    "cdn-lfs-us-1.hf.co",
    "transfer.xethub.hf.co",
    "transfer.xethub-eu.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
})


class HuggingFaceRedirects(HTTPRedirectHandler):
    def __init__(self, *, download_path: str | None) -> None:
        self.download_path = download_path

    def _allows_path(self, host: str, path: str) -> bool:
        if self.download_path is None:
            return path == "/api/models" or path.startswith("/api/models/")
        if host != _HUB:
            return True
        repo_path, marker, file_path = self.download_path.partition("/resolve/")
        return path == self.download_path or (
            bool(marker) and path == f"/api/resolve-cache/models{repo_path}/{file_path}"
        )

    def validate(self, url: str) -> None:
        try:
            parts = urlsplit(url)
            host = parts.hostname
            hosts = _DOWNLOAD_HOSTS if self.download_path is not None else {_HUB}
            valid = (
                parts.scheme == "https"
                and host in hosts
                and parts.netloc.lower() in (host, f"{host}:443")
                and not parts.fragment
                and self._allows_path(host, unquote(parts.path))
            )
        except ValueError:
            valid = False
        if not valid:
            raise URLError("Hugging Face destination refused")

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_huggingface(request: Request, timeout: float, *, download: bool):
    download_path = unquote(urlsplit(request.full_url).path) if download else None
    policy = HuggingFaceRedirects(download_path=download_path)
    policy.validate(request.full_url)
    return build_opener(policy).open(request, timeout=timeout)

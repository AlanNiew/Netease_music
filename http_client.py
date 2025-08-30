"""
A simple, reusable HTTP client built on top of the requests library.

Features:
- GET and POST helpers (JSON and application/x-www-form-urlencoded)
- Support for custom headers and cookies (client-wide defaults and per-request overrides)
- Base URL support for relative paths
- Timeout configuration
- Error details printed for HTTP errors and request exceptions
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Mapping, MutableMapping, Optional, Union
from urllib.parse import urljoin

import requests


JSON = Union[Dict[str, Any], list, str, int, float, bool, None]
HeadersType = Optional[Mapping[str, str]]
CookiesType = Optional[Mapping[str, str]]


class HttpClient:
    """A thin wrapper around requests.Session providing convenient helpers.

    Parameters
    ----------
    base_url: Optional[str]
        If provided, relative request URLs will be joined with this base URL.
    default_headers: Optional[Mapping[str, str]]
        Headers applied to every request unless overridden per-call.
    default_cookies: Optional[Mapping[str, str]]
        Cookies applied to every request unless overridden per-call.
    timeout: float
        Default timeout (seconds) used if not specified per-call.
    verify_ssl: bool
        Whether to verify TLS certificates. Defaults to True.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_headers: HeadersType = None,
        default_cookies: CookiesType = None,
        timeout: float = 30.0,
        verify_ssl: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.default_timeout = timeout
        self.verify_ssl = verify_ssl

        self.session = requests.Session()

        if default_headers:
            # Copy to avoid mutating input
            self.session.headers.update(dict(default_headers))

        if default_cookies:
            # Copy to avoid mutating input
            self.session.cookies.update(dict(default_cookies))

    # ------------------------------- Public API -------------------------------
    def get(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: HeadersType = None,
        cookies: CookiesType = None,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
    ) -> requests.Response:
        """Send a GET request.

        Returns the Response object. Raises on errors after printing details.
        """
        return self._request(
            method="GET",
            url=url,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout=timeout,
            allow_redirects=allow_redirects,
        )

    def post_json(
        self,
        url: str,
        *,
        json: JSON = None,
        headers: HeadersType = None,
        cookies: CookiesType = None,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
    ) -> requests.Response:
        """Send a POST request with a JSON body.

        The appropriate Content-Type header is set automatically if not provided.
        Returns the Response object. Raises on errors after printing details.
        """
        merged_headers = self._merge_headers(headers)
        if "Content-Type" not in merged_headers:
            merged_headers["Content-Type"] = "application/json"

        return self._request(
            method="POST",
            url=url,
            json=json,
            headers=merged_headers,
            cookies=cookies,
            timeout=timeout,
            allow_redirects=allow_redirects,
        )

    def post_form(
        self,
        url: str,
        *,
        data: Optional[Mapping[str, Any]] = None,
        headers: HeadersType = None,
        cookies: CookiesType = None,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
    ) -> requests.Response:
        """Send a POST request with application/x-www-form-urlencoded body.

        Returns the Response object. Raises on errors after printing details.
        """
        merged_headers = self._merge_headers(headers)
        if "Content-Type" not in merged_headers:
            merged_headers["Content-Type"] = "application/x-www-form-urlencoded"

        return self._request(
            method="POST",
            url=url,
            data=data,
            headers=merged_headers,
            cookies=cookies,
            timeout=timeout,
            allow_redirects=allow_redirects,
        )

    # ------------------------------ Core request ------------------------------
    def _request(
        self,
        *,
        method: str,
        url: str,
        params: Optional[Mapping[str, Any]] = None,
        json: JSON = None,
        data: Optional[Mapping[str, Any]] = None,
        files: Optional[Mapping[str, Any]] = None,
        headers: HeadersType = None,
        cookies: CookiesType = None,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
    ) -> requests.Response:
        full_url = self._resolve_url(url)
        merged_headers = self._merge_headers(headers)
        merged_cookies = self._merge_cookies(cookies)

        try:
            response = self.session.request(
                method=method.upper(),
                url=full_url,
                params=dict(params) if params else None,
                json=json,
                data=dict(data) if data else None,
                files=files,
                headers=merged_headers,
                cookies=merged_cookies,
                timeout=self._effective_timeout(timeout),
                allow_redirects=allow_redirects,
                verify=self.verify_ssl,
            )

            # Raise for HTTP errors with detailed printing
            try:
                response.raise_for_status()
            except requests.HTTPError as http_error:
                self._print_http_error(response, http_error)
                raise

            return response

        except requests.RequestException as req_exc:
            self._print_request_exception(full_url, req_exc)
            raise

    # ------------------------------ Helper methods ----------------------------
    def _resolve_url(self, url: str) -> str:
        if self.base_url and not url.lower().startswith(("http://", "https://")):
            return urljoin(self.base_url + "/", url.lstrip("/"))
        return url

    def _effective_timeout(self, timeout: Optional[float]) -> float:
        return timeout if timeout is not None else self.default_timeout

    def _merge_headers(self, headers: HeadersType) -> MutableMapping[str, str]:
        merged: Dict[str, str] = dict(self.session.headers) if self.session.headers else {}
        if headers:
            merged.update(dict(headers))
        return merged

    def _merge_cookies(self, cookies: CookiesType) -> Dict[str, str]:
        merged: Dict[str, str] = {}
        # requests' session.cookies is a RequestsCookieJar; convert to simple dict
        if self.session.cookies:
            for key in self.session.cookies.keys():
                merged[key] = self.session.cookies.get(key)  # type: ignore[arg-type]
        if cookies:
            merged.update(dict(cookies))
        return merged

    def _print_http_error(self, response: requests.Response, error: Exception) -> None:
        status = response.status_code
        url = response.url
        method = response.request.method if response.request else "?"
        snippet = self._safe_text_snippet(response)
        message = (
            f"HTTP error {status} for {method} {url}\n"
            f"Response headers: {dict(response.headers)}\n"
            f"Response body (first 1000 chars):\n{snippet}\n"
            f"Error: {error}"
        )
        print(message, file=sys.stderr)

    def _print_request_exception(self, url: str, error: Exception) -> None:
        print(f"Request exception for {url}: {error}", file=sys.stderr)

    def _safe_text_snippet(self, response: requests.Response, limit: int = 1000) -> str:
        try:
            text = response.text
        except Exception:
            # Fallback if decoding fails
            text = response.content[:limit].decode("utf-8", errors="replace") if response.content else ""
        if len(text) > limit:
            return text[:limit] + "... [truncated]"
        return text


__all__ = ["HttpClient", "JSON"]


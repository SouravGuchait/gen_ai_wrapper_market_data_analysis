from collections.abc import Mapping
from dataclasses import dataclass

import httpx

_DROPPED_ON_BUFFER = frozenset({"content-encoding", "content-length", "transfer-encoding"})


class DjangoAPIError(Exception):
    """A safe, transport-level error communicating with Django."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code: int = status_code


@dataclass(frozen=True)
class _PreparedRequest:
    method: str
    path: str
    headers: Mapping[str, str] | None = None
    params: Mapping[str, str] | None = None
    json_body: dict[str, object] | None = None
    accept_error: bool = False


class DjangoClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = 1_048_576,
        host_header: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
            follow_redirects=False,
        )
        self._max_response_bytes: int = max_response_bytes
        trimmed = host_header.strip() if host_header is not None else ""
        self._host_header: str | None = trimmed or None

    def _request_headers(self, headers: Mapping[str, str] | None) -> dict[str, str]:
        merged = dict(headers or {})
        if self._host_header is None:
            return merged
        if any(name.lower() == "host" for name in merged):
            return merged
        merged["Host"] = self._host_header
        return merged

    async def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        json: dict[str, object] | None = None,
    ) -> httpx.Response:
        return await self._exchange(_PreparedRequest(method, path, headers, params, json, False))

    async def read(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """GET that returns Django error statuses. Timeouts and size limits still raise."""
        prepared = _PreparedRequest("GET", path, headers, params, None, True)
        return await self._exchange(prepared)

    async def _exchange(self, prepared: _PreparedRequest) -> httpx.Response:
        try:
            async with self._client.stream(
                prepared.method,
                prepared.path.lstrip("/"),
                headers=self._request_headers(prepared.headers),
                params=prepared.params,
                json=prepared.json_body,
            ) as response:
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > self._max_response_bytes:
                        raise DjangoAPIError(
                            "Django response exceeded configured size limit",
                            status_code=response.status_code,
                        )
                # aiter_bytes already decoded gzip. Keeping Content-Encoding
                # makes httpx decode the plain body a second time.
                decoded = bytes(body)
                headers = [
                    (name, value)
                    for name, value in response.headers.multi_items()
                    if name.lower() not in _DROPPED_ON_BUFFER
                ]
                headers.append(("content-length", str(len(decoded))))
                response = httpx.Response(
                    status_code=response.status_code,
                    headers=headers,
                    content=decoded,
                    request=response.request,
                )
                if response.is_error and not prepared.accept_error:
                    raise DjangoAPIError(
                        "Django returned an unsuccessful response", status_code=response.status_code
                    )
                return response
        except httpx.TimeoutException as exc:
            raise DjangoAPIError("Django request timed out", status_code=0) from exc
        except httpx.RequestError as exc:
            raise DjangoAPIError("Django request failed", status_code=0) from exc

    async def aclose(self) -> None:
        await self._client.aclose()

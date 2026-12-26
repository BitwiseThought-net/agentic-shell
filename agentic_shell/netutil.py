"""Network helpers shared by the LLM providers: URL display/redaction, a small stdlib HTTP client
(separate connect/read timeouts, TCP keepalive, no redirects) and the policy that refuses the IANA
documentation domains."""
import http.client
import json
import re
import socket
import urllib.parse


def normalize_base_url(raw):
    """'https://h:4000/', '.../v1' and '.../v1/' all become the proxy root (path prefixes are kept)."""
    base = (raw or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def display_url(url):
    """The URL without any user:password@ part, safe to print."""
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.hostname:
            host = parts.hostname + (f":{parts.port}" if parts.port else "")
            return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        pass
    return url


def redact(text, secret):
    """Removes the API key from any text that might be shown or logged."""
    return text.replace(secret, "***") if secret else text


def keepalive_socket_options():
    """A non-streaming completion sends nothing until the model finishes; probe so idle-dropping NATs keep the link."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 60), ("TCP_KEEPCNT", 5)):
        if hasattr(socket, name):  # not every OS has these
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


# IANA reserves these names for documentation (RFC 2606). They are not services, and their operator asks
# that they not be relied on for testing or monitoring. The shell therefore never contacts them, which also
# means a placeholder pasted from documentation can never send a real API key to a server you do not own.
RESERVED_DOCUMENTATION_DOMAINS = ("example.com", "example.net", "example.org")


def reserved_documentation_host(host):
    """True for example.com / .net / .org (and any subdomain) and the reserved .example TLD."""
    name = (host or "").lower().rstrip(".")
    return (name == "example" or name.endswith(".example")
            or any(name == d or name.endswith("." + d) for d in RESERVED_DOCUMENTATION_DOMAINS))


def reserved_host_message(host):
    return (f"'{host}' is a reserved documentation domain (example.com/.net/.org). It is not a service and must "
            "not be used for testing or monitoring; replace it with your real server address")


def hostname_of(url):
    try:
        return urllib.parse.urlsplit(url).hostname
    except ValueError:
        return None


def http_request(method, url, headers, payload, connect_timeout, read_timeout):
    """
    Minimal stdlib HTTP(S) client returning (status, body_text). Separate connect and read
    timeouts, TCP keepalive, no redirects, no proxies. Raises ValueError for a bad URL and
    OSError / http.client.HTTPException (TimeoutError included) for network failures.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the URL must start with http:// or https:// (for example https://litellm.example.com:4000)")
    if reserved_documentation_host(parts.hostname):
        raise ValueError(reserved_host_message(parts.hostname))
    https = parts.scheme == "https"
    port = parts.port or (443 if https else 80)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    connection_class = http.client.HTTPSConnection if https else http.client.HTTPConnection
    connection = connection_class(parts.hostname, port, timeout=connect_timeout)
    try:
        connection.connect()
        for level, option, value in keepalive_socket_options():
            try:
                connection.sock.setsockopt(level, option, value)
            except OSError:
                pass
        connection.sock.settimeout(read_timeout)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request_headers = dict(headers)
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        connection.request(method, target, body=body, headers=request_headers)
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()


def error_text(body_text, secrets, limit=300):
    """A readable message from an OpenAI/LiteLLM-style error body. ``secrets`` (one string or several) are
    redacted BEFORE truncation, so a secret can never survive by being cut in half."""
    message = body_text
    try:
        data = json.loads(body_text)
        if isinstance(data, dict):
            error = data.get("error")
            candidate = error.get("message") if isinstance(error, dict) else (error or data.get("detail") or data.get("message"))
            if isinstance(candidate, str) and candidate.strip():
                message = candidate
    except ValueError:
        pass
    text = str(message)
    for secret in ([secrets] if isinstance(secrets, str) else (secrets or [])):
        text = redact(text, secret)
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def models_listed(body_text):
    """Model ids from a GET /models answer, or None if the body isn't a recognised shape.
    Accepts {"data": [{"id": ...}]} (OpenAI style) and a bare list of objects (Together style)."""
    try:
        data = json.loads(body_text)
        items = data["data"] if isinstance(data, dict) else data
        if not isinstance(items, list):
            return None
        return [m["id"] for m in items if isinstance(m, dict) and "id" in m]
    except (ValueError, KeyError, TypeError):
        return None

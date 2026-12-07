"""Read-only local HTTP server for a generated facetselfcal report."""

import json
import mimetypes
import os
import re
import threading
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


_REPORT_SUFFIXES = frozenset((".html", ".css", ".js", ".gif", ".jpg", ".jpeg", ".png", ".svg", ".webp"))
_CSS_URL = re.compile(r"""url\(\s*['"]?([^)'"]+)['"]?\s*\)""", re.IGNORECASE)
_URL_KEYS = frozenset(("src", "plain", "href", "url", "path", "file", "image"))


def _json_url_values(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in _URL_KEYS and isinstance(item, str):
                yield item
            else:
                yield from _json_url_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_url_values(item)


def _is_within(path, parent):
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self._collect(attrs)

    def handle_startendtag(self, tag, attrs):
        self._collect(attrs)

    def _collect(self, attrs):
        for name, value in attrs:
            if value is None:
                continue
            if name in ("href", "src", "poster"):
                self.urls.append(value)
            elif name == "data-plain":
                self.urls.append(value)
            elif name in ("data-blink-images", "data-frames"):
                try:
                    self.urls.extend(_json_url_values(json.loads(value)))
                except (TypeError, ValueError):
                    continue
            elif name == "srcset":
                self.urls.extend(item.strip().split()[0] for item in value.split(",") if item.strip())


def _collect_allowed_files(run_directory, site_directory):
    """Return URL-path to resolved-file mappings for report files and local links."""
    run_root = Path(run_directory).resolve(strict=True)
    site_root = Path(site_directory).resolve(strict=True)
    if not run_root.is_dir() or not site_root.is_dir() or not _is_within(site_root, run_root):
        raise ValueError("The HTML report directory must be inside the run directory.")

    allowed = {}

    def add_file(path):
        path = Path(path)
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            return
        if not resolved.is_file() or not _is_within(resolved, run_root):
            return
        try:
            normalized = Path(os.path.abspath(path))
            route = "/" + normalized.relative_to(run_root).as_posix()
        except ValueError:
            return
        allowed[route] = resolved

    report_pages = []
    for path in site_root.rglob("*"):
        if any(part.startswith(".") for part in path.relative_to(site_root).parts):
            continue
        if path.suffix.lower() not in _REPORT_SUFFIXES or not path.is_file():
            continue
        add_file(path)
        if path.suffix.lower() == ".html":
            report_pages.append(path)

    def add_url(value, source_file):
        try:
            parsed = urlsplit(value.strip())
        except ValueError:
            return
        if parsed.scheme or parsed.netloc or not parsed.path:
            return
        local_path = unquote(parsed.path)
        if "\x00" in local_path or "\\" in local_path:
            return
        target = run_root / local_path.lstrip("/") if local_path.startswith("/") else source_file.parent / local_path
        add_file(target)

    for page in report_pages:
        try:
            parser = _LinkParser()
            parser.feed(page.read_text(encoding="utf-8", errors="replace"))
            for value in parser.urls:
                add_url(value, page)
        except OSError:
            continue

    for path in tuple(allowed.values()):
        if path.suffix.lower() != ".css":
            continue
        try:
            for value in _CSS_URL.findall(path.read_text(encoding="utf-8", errors="replace")):
                add_url(value, path)
        except OSError:
            continue

    return allowed


class _ReportRequestHandler(BaseHTTPRequestHandler):
    server_version = "facetselfcal-report"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_request(self, code="-", size="-"):
        pass

    def do_GET(self):
        self._serve(head_only=False)

    def do_HEAD(self):
        self._serve(head_only=True)

    def do_POST(self):
        self._method_not_allowed()

    def do_PUT(self):
        self._method_not_allowed()

    def do_PATCH(self):
        self._method_not_allowed()

    def do_DELETE(self):
        self._method_not_allowed()

    def do_OPTIONS(self):
        self._method_not_allowed()

    def _method_not_allowed(self):
        self._send_text(405, b"Method not allowed\n", allow="GET, HEAD")

    def _send_text(self, status, body, allow=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        if allow:
            self.send_header("Allow", allow)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _valid_host(self):
        host_header = self.headers.get("Host", "")
        try:
            parsed = urlsplit("//" + host_header)
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            return False
        listening_port = self.server.server_address[1]
        return host in ("127.0.0.1", "localhost") and port in (None, listening_port)

    def _route(self):
        if not self._valid_host():
            return None
        try:
            path = unquote(urlsplit(self.path).path)
        except ValueError:
            return None
        if not path.startswith("/") or "\x00" in path or "\\" in path:
            return None
        parts = path.split("/")[1:]
        if any(part in (".", "..") for part in parts):
            return None
        if path == "/":
            return self.server.entry_route
        if path.endswith("/"):
            path += "index.html"
        return path

    def _serve(self, head_only):
        route = self._route()
        target = self.server.allowed_files.get(route) if route is not None else None
        if target is None:
            self._send_text(404, b"Not found\n")
            return
        file_obj = None
        try:
            resolved = target.resolve(strict=True)
            if resolved != target or not resolved.is_file() or not _is_within(resolved, self.server.run_root):
                self._send_text(404, b"Not found\n")
                return
            file_obj = resolved.open("rb")
            file_size = os.fstat(file_obj.fileno()).st_size
        except (FileNotFoundError, OSError, RuntimeError):
            if file_obj is not None:
                file_obj.close()
            self._send_text(404, b"Not found\n")
            return

        with file_obj:
            self.close_connection = True
            content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            if not head_only:
                try:
                    while True:
                        chunk = file_obj.read(1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    return


class _LocalReportHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ReportServer:
    """Serve only report pages and the in-run files they explicitly reference."""

    def __init__(self, run_directory, site_directory, host="127.0.0.1", port=8000):
        self.run_root = Path(run_directory).resolve(strict=True)
        self.site_root = Path(site_directory).resolve(strict=True)
        self.host = host
        self.port = int(port)
        if self.host != "127.0.0.1":
            raise ValueError("The HTML report viewer must bind to 127.0.0.1.")
        if not 1 <= self.port <= 65535:
            raise ValueError("The HTML report viewer port must be between 1 and 65535.")

        self.entry_route = "/" + (self.site_root / "index.html").relative_to(self.run_root).as_posix()
        self.allowed_files = _collect_allowed_files(self.run_root, self.site_root)
        if self.entry_route not in self.allowed_files:
            raise FileNotFoundError("The HTML report index does not exist.")
        self._httpd = _LocalReportHTTPServer(
            (self.host, self.port),
            _ReportRequestHandler,
        )
        self._httpd.run_root = self.run_root
        self._httpd.entry_route = self.entry_route
        self._httpd.allowed_files = self.allowed_files
        self._thread = None

    @property
    def url(self):
        port = self._httpd.server_address[1]
        return "http://127.0.0.1:{}/{}".format(port, self.entry_route.lstrip("/"))

    def start(self):
        if self._thread is not None:
            raise RuntimeError("The HTML report viewer is already running.")
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="facetselfcal-html-viewer",
            daemon=True,
        )
        try:
            self._thread.start()
        except (OSError, RuntimeError):
            self._thread = None
            self._httpd.server_close()
            raise
        return self.url

    def refresh(self):
        self.allowed_files = _collect_allowed_files(self.run_root, self.site_root)
        if self.entry_route not in self.allowed_files:
            raise FileNotFoundError("The HTML report index does not exist.")
        self._httpd.allowed_files = self.allowed_files

    def stop(self):
        if self._thread is None:
            self._httpd.server_close()
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise RuntimeError("The HTML report viewer did not stop cleanly.")
        self._thread = None

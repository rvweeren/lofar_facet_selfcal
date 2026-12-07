import http.client
import io
import socket
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from facetselfcal.arguments import option_parser
from facetselfcal.report_server import ReportServer


class ReportServerTests(unittest.TestCase):
    def test_cli_option_and_port(self):
        with patch("sys.argv", ["facetselfcal", "--serve-html", "--serve-html-port", "8123", "input.ms"]):
            args = option_parser()
        self.assertTrue(args.serve_html)
        self.assertEqual(args.serve_html_port, 8123)

    def test_cli_rejects_out_of_range_port(self):
        with patch("sys.argv", ["facetselfcal", "--serve-html-port", "65536", "input.ms"]):
            with self.assertRaises(SystemExit) as raised:
                option_parser()
        self.assertEqual(raised.exception.code, 2)

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_root = Path(self.temporary_directory.name)
        self.site_root = self.run_root / "html_overview"
        self.site_root.mkdir()
        (self.site_root / "assets").mkdir()
        (self.run_root / "products").mkdir()
        (self.site_root / "assets" / "report.css").write_text("body { color: black; }")
        (self.site_root / "assets" / "report.js").write_text("/* report script */")
        (self.run_root / "products" / "result.txt").write_text("linked product")
        (self.run_root / "products" / "sequence.txt").write_text("linked sequence frame")
        (self.run_root / "private.txt").write_text("not linked")
        (self.site_root / "index.html").write_text(
            '<link rel="stylesheet" href="assets/report.css">'
            '<script src="assets/report.js"></script>'
            '<a href="../products/result.txt">result</a>'
            '<div data-frames=\'{"cycle":[{"src":"../products/sequence.txt"}]}\'>'
            '<a href="../outside-link.txt">outside symlink</a>'
        )
        self.outside_directory = tempfile.TemporaryDirectory()
        self.outside_file = Path(self.outside_directory.name) / "outside.txt"
        self.outside_file.write_text("outside run")
        (self.run_root / "outside-link.txt").symlink_to(self.outside_file)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.server = ReportServer(self.run_root, self.site_root, port=self.port)
        self.server.start()

    def tearDown(self):
        self.server.stop()
        self.outside_directory.cleanup()
        self.temporary_directory.cleanup()

    def request(self, path, method="GET", headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        body = response.read()
        result = response.status, body
        connection.close()
        return result

    def test_serves_report_and_linked_local_product(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"linked product", self.request("/products/result.txt")[1])
        self.assertIn(b"linked sequence frame", self.request("/products/sequence.txt")[1])
        self.assertEqual(self.request("/html_overview/assets/report.css")[0], 200)

    def test_requests_do_not_write_access_logs_to_stderr(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(self.request("/")[0], 200)
            self.assertEqual(self.request("/private.txt")[0], 404)
            self.assertEqual(self.request("/", method="POST")[0], 405)
        self.assertEqual(stderr.getvalue(), "")

    def test_does_not_serve_unlinked_run_files_or_symlink_targets(self):
        self.assertEqual(self.request("/private.txt")[0], 404)
        self.assertEqual(self.request("/outside-link.txt")[0], 404)
        self.assertEqual(self.request("/products/")[0], 404)

    def test_rejects_traversal_and_non_read_methods(self):
        self.assertEqual(self.request("/html_overview/%2e%2e/private.txt")[0], 404)
        self.assertEqual(self.request("/private.txt", method="POST")[0], 405)

    def test_refuses_non_loopback_bind(self):
        with self.assertRaises(ValueError):
            ReportServer(self.run_root, self.site_root, host="0.0.0.0", port=self.port)

    def test_refresh_adds_new_report_references(self):
        (self.run_root / "products" / "next.txt").write_text("next product")
        with (self.site_root / "index.html").open("a") as report:
            report.write('<a href="../products/next.txt">next</a>')
        self.server.refresh()
        status, body = self.request("/products/next.txt")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"next product")

    def test_rejects_non_loopback_host_header(self):
        status, _ = self.request("/", headers={"Host": "attacker.example"})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()

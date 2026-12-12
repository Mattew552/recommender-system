from contextlib import redirect_stderr
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import URLError

from pipeline import download as loader


class Response(BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class DownloadTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.data = Path(directory)
        self.target = self.data / "Books.jsonl"
        self.partial = self.target.with_suffix(".jsonl.part")
        self.fetch = self.enterContext(patch.object(loader, "urlopen"))
        self.enterContext(patch.object(loader, "sleep"))
        self.enterContext(redirect_stderr(StringIO()))

    def test_reuses_local_source_with_json_extension(self):
        source = self.target.with_suffix(".json")
        source.write_bytes(b'{"local":true}\n')
        self.assertEqual(loader.download("Books", self.data), source)
        self.fetch.assert_not_called()

    def test_resumes_truncated_response_and_publishes_complete_file(self):
        def respond(request, *, timeout):
            if request.get_header("Range") is None:
                return Response(b"abc", **{"Content-Length": "6", "ETag": '"v1"'})
            self.assertEqual(request.get_header("Range"), "bytes=3-")
            self.assertEqual(request.get_header("If-range"), '"v1"')
            self.assertEqual(self.partial.read_bytes(), b"abc")
            self.assertFalse(self.target.exists())
            return Response(
                b"def", status=206, **{"Content-Range": "bytes 3-5/6", "ETag": '"v1"'}
            )

        self.fetch.side_effect = respond
        self.assertEqual(loader.download("Books", self.data), self.target)
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertEqual(list(self.data.iterdir()), [self.target])

    def test_resumes_on_next_invocation_after_retries_are_exhausted(self):
        self.fetch.side_effect = [
            Response(b"abc", **{"Content-Length": "6", "ETag": '"v1"'}),
            URLError("connection lost"),
        ]
        with patch.object(loader, "RETRIES_WITHOUT_PROGRESS", 1):
            with self.assertRaises(URLError):
                loader.download("Books", self.data)

        self.assertFalse(self.target.exists())
        self.assertEqual(self.partial.read_bytes(), b"abc")
        self.fetch.reset_mock()
        self.fetch.side_effect = None
        self.fetch.return_value = Response(
            b"def", status=206, **{"Content-Range": "bytes 3-5/6", "ETag": '"v1"'}
        )

        self.assertEqual(loader.download("Books", self.data), self.target)
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertEqual(self.fetch.call_args.args[0].get_header("Range"), "bytes=3-")

    def test_inconsistent_resume_headers_leave_partial_file_intact(self):
        metadata = self.data / "Books.jsonl.part.meta"
        self.partial.write_bytes(b"abc")
        metadata.write_text('"v1"\n6\n')
        for etag, interval in [('"v1"', "bytes 2-5/6"), ('"v2"', "bytes 3-5/6")]:
            with self.subTest(etag=etag, interval=interval):
                self.fetch.return_value = Response(
                    b"def", status=206, **{"Content-Range": interval, "ETag": etag}
                )
                with self.assertRaisesRegex(OSError, "диапазон"):
                    loader.transfer("https://example.org/reviews", self.partial, metadata)
                self.assertEqual(self.partial.read_bytes(), b"abc")

    def test_replaces_partial_file_when_server_returns_a_new_version(self):
        self.fetch.side_effect = [
            Response(b"abc", **{"Content-Length": "6", "ETag": '"v1"'}),
            Response(b"new", **{"Content-Length": "3", "ETag": '"v2"'}),
        ]

        self.assertEqual(loader.download("Books", self.data), self.target)
        self.assertEqual(self.target.read_bytes(), b"new")

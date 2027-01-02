"""Run `python scripts/serve_review.py [data/review/<walk>.json]` on the review PC."""

import argparse
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "data/review/t6-203-walk1.json"


def valid_labels(payload, floors):
    if not isinstance(payload, dict) or not isinstance(payload.get("marks"), dict):
        return False
    for key, mark in payload["marks"].items():
        if not isinstance(mark, dict) or mark.get("id") != key or mark.get("floor") not in floors:
            return False
        if mark.get("actual") not in ("门", "窗", "墙", "空缺", "不确定"):
            return False
        segment = mark.get("segment")
        if not isinstance(segment, list) or not 4 <= len(segment) <= 6:
            return False
        if not all(type(v) in (int, float) and -1e6 < v < 1e6 and math.isfinite(v) for v in segment):
            return False
    return isinstance(payload.get("notes"), str)


def handler(path, title):
    raw = path.read_bytes()
    floors = [f["id"] for f in json.loads(raw)["floors"]]
    labels = path.with_suffix(".labels.json")
    lock = threading.Lock()

    def read():
        if labels.exists():
            return json.loads(labels.read_bytes())
        return {"walk": path.stem, "revision": 0, "marks": {}, "notes": ""}

    class Review(BaseHTTPRequestHandler):
        def send(self, data, mime="application/json", status=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send((HERE / "review_openings.html").read_bytes(), "text/html")
            elif self.path == "/map":
                self.send(raw)
            elif self.path == "/labels":
                with lock:
                    self.send(dict(read(), title=title))
            else:
                self.send_error(404)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if (self.path != "/labels" or self.headers.get("Origin") != origin
                    or self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size))
                if not valid_labels(body, floors) or body.get("walk") != path.stem:
                    return self.send_error(400)
                with lock:
                    revision = read()["revision"]
                    if body.get("revision") != revision:
                        return self.send_error(409)
                    state = dict(walk=path.stem, revision=revision+1, marks=body["marks"], notes=body["notes"])
                    tmp = labels.with_suffix(".tmp")
                    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
                    tmp.replace(labels)
                self.send({"revision": revision+1})
            except (ValueError, TypeError):
                self.send_error(400)
            except OSError:
                self.send_error(500)

    return Review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--title")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    title = args.title or ("第 1 场 · T6-203" if args.path.stem == DEFAULT.stem else args.path.stem)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.path, title)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        server.serve_forever()

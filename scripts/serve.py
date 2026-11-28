"""Serve the static replay and accept the preview runner's host/port arguments."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--strictPort", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "dist"
    with ThreadingHTTPServer((args.host, args.port), partial(SimpleHTTPRequestHandler, directory=root)) as server:
        print(f"Serving Match Replay at http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

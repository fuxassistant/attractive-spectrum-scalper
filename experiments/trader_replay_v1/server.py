"""Loopback-only game server with an explicit static asset allow-list."""
from __future__ import annotations
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from .game import ReplayGame, encoded


def handler(game):
    lock = threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self, value, status=200, mime='application/json; charset=utf-8'):
            body = value if isinstance(value, bytes) else encoded(value).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff'); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path)
            with lock:
                if path.path == '/api/scenes': return self.respond(game.catalog)
                if path.path == '/api/receipt':
                    try: return self.respond(game.receipt(parse_qs(path.query).get('session_id', [''])[0]))
                    except ValueError as exc: return self.respond(dict(error=str(exc)), 400)
                files = {'/': ('index.html', 'text/html'), '/index.html': ('index.html', 'text/html'),
                         '/app.js': ('app.js', 'application/javascript'), '/app.css': ('app.css', 'text/css'),
                         '/static/app.js': ('app.js', 'application/javascript'), '/static/app.css': ('app.css', 'text/css')}
                if path.path not in files: return self.respond(dict(error='Не найдено'), 404)
                name, mime = files[path.path]; asset = Path(__file__).parent / 'static' / name
                return self.respond(asset.read_bytes(), mime=mime + '; charset=utf-8')

        def do_POST(self):
            # Same-origin local UI only; no network binding or arbitrary files.
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                return self.respond(dict(error='Требуется тот же источник'), 403)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length > 16384: raise ValueError('Слишком большой запрос')
                data = json.loads(self.rfile.read(length)); path = urlparse(self.path).path
                with lock:
                    if path == '/api/session': value = game.start(data['scene_id'])
                    elif path == '/api/action': value = game.action(**data)
                    elif path == '/api/advance': value = game.advance(**data)
                    elif path == '/api/reset': value = game.reset(**data)
                    elif path == '/api/loss': value = game.loss(**data)
                    else: return self.respond(dict(error='Не найдено'), 404)
                self.respond(value)
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(dict(error=str(exc)), 400)

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--data', required=True); parser.add_argument('--port', type=int, default=8774)
    args = parser.parse_args(); game = ReplayGame(args.data)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(game))
    print(f'Trader replay: http://127.0.0.1:{args.port}/', flush=True); server.serve_forever()

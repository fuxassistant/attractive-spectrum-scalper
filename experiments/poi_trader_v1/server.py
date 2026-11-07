"""Serve only prefix-filtered machine state and public aggregate summaries."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import threading
from urllib.parse import urlparse,parse_qs
from experiments.poi_interaction_v1.game import encoded
from .game import TraderGame


class ObserverServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR could allow two viewers to bind the same port.
    allow_reuse_address=False


def handler(game):
    lock=threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self,value,status=200,mime='application/json'):
            body=value if isinstance(value,bytes) else encoded(value).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlparse(self.path)
            with lock:
                if path.path=='/api/scenes':return self.respond(game.catalog)
                if path.path=='/api/summary':return self.respond(game.summary)
                if path.path=='/api/receipt':
                    try:return self.respond(game.receipt(parse_qs(path.query).get('session_id',[''])[0]))
                    except ValueError as e:return self.respond(dict(error=str(e)),400)
                files={'/':('index.html','text/html'),'/static/app.js':('app.js','application/javascript'),'/static/app.css':('app.css','text/css')}
                if path.path not in files:return self.respond(dict(error='Не найдено'),404)
                name,mime=files[path.path];return self.respond((Path(__file__).parent/'static'/name).read_bytes(),mime=mime)
        def do_POST(self):
            if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                return self.respond(dict(error='Требуется тот же источник'),403)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=16384:raise ValueError('Неверный размер запроса')
                data=json.loads(self.rfile.read(n));path=urlparse(self.path).path
                with lock:
                    routes={'/api/session':game.start,'/api/advance':game.advance,'/api/reset':game.reset}
                    if path not in routes:return self.respond(dict(error='Не найдено'),404)
                    result=routes[path](**data)
                self.respond(result)
            except (ValueError,KeyError,TypeError) as e:self.respond(dict(error=str(e)),400)
    return Handler


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--port',type=int,default=8776)
    a=p.parse_args();server=ObserverServer(('127.0.0.1',a.port),handler(TraderGame(a.data)))
    print(f'POI mechanical trader: http://127.0.0.1:{a.port}/',flush=True);server.serve_forever()

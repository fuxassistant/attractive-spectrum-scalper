"""Loopback-only POI observer with private future and explicit static routes."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import urlparse,parse_qs
from .game import POIGame,encoded


def handler(game):
    lock=threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self,value,status=200,mime='application/json; charset=utf-8'):
            body=value if isinstance(value,bytes) else encoded(value).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlparse(self.path)
            with lock:
                if path.path=='/api/scenes':return self.respond(game.catalog)
                if path.path=='/api/receipt':
                    try:return self.respond(game.receipt(parse_qs(path.query).get('session_id',[''])[0]))
                    except ValueError as e:return self.respond(dict(error=str(e)),400)
                files={'/':('index.html','text/html'),'/index.html':('index.html','text/html'),
                       '/app.js':('app.js','application/javascript'),'/app.css':('app.css','text/css'),
                       '/static/app.js':('app.js','application/javascript'),'/static/app.css':('app.css','text/css')}
                if path.path not in files:return self.respond(dict(error='Не найдено'),404)
                name,mime=files[path.path];return self.respond((Path(__file__).parent/'static'/name).read_bytes(),mime=mime+'; charset=utf-8')
        def do_POST(self):
            if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                return self.respond(dict(error='Требуется тот же источник'),403)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if n<0 or n>16384:raise ValueError('Размер запроса')
                data=json.loads(self.rfile.read(n));path=urlparse(self.path).path
                with lock:
                    routes={'/api/session':game.start,'/api/action':game.action,'/api/advance':game.advance,'/api/reset':game.reset,'/api/loss':game.loss}
                    if path not in routes:return self.respond(dict(error='Не найдено'),404)
                    value=routes[path](**data)
                self.respond(value)
            except (ValueError,TypeError,KeyError) as e:self.respond(dict(error=str(e)),400)
    return Handler


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--port',type=int,default=8775)
    a=p.parse_args();server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(POIGame(a.data)))
    print(f'POI interaction: http://127.0.0.1:{a.port}/',flush=True);server.serve_forever()

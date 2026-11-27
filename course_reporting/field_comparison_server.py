"""Loopback-only, app-owned comparison page. Uploaded meshes remain in memory."""
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import threading
from urllib.parse import unquote, urlsplit


class FieldComparisonServer:
    def __init__(self):
        token=secrets.token_urlsafe(32);lock=threading.Lock()
        page=Path(__file__).with_name('web')/'field-comparison.html'
        web=page.parent.resolve()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def send(self,status,data,kind='application/json'):
                self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8')
                self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
                self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; font-src 'self'; frame-ancestors 'none'")
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            def valid_host(self):
                return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
            def do_GET(self):
                if not self.valid_host():self.send(404,b'{}');return
                path=unquote(urlsplit(self.path).path)
                if path=='/':target=page
                elif path.startswith('/course/'):
                    target=(web/path[len('/course/'):]).resolve()
                    if not target.is_relative_to(web):self.send(404,b'{}');return
                else:self.send(404,b'{}');return
                if not target.is_file():self.send(404,b'{}');return
                if target.suffix=='.html':
                    text=target.read_text(encoding='utf8')
                    text=text.replace('<meta charset="utf-8">','<meta charset="utf-8"><meta name="map-local-token" content="'+token+'">',1)
                    self.send(200,text.encode('utf8'),'text/html')
                else:
                    self.send_response(200)
                    download=target.suffix.lower() in ('.vtu','.vtp','.vtm','.zip','.3mf','.gcode')
                    self.send_header('Content-Type','application/octet-stream' if download else (mimetypes.guess_type(target.name)[0] or 'application/octet-stream'))
                    if download:self.send_header('Content-Disposition',f'attachment; filename="{target.name}"')
                    self.send_header('Content-Length',str(target.stat().st_size))
                    self.send_header('X-Content-Type-Options','nosniff')
                    self.end_headers()
                    try:
                        with target.open('rb') as stream:
                            while chunk:=stream.read(65536):self.wfile.write(chunk)
                    except (BrokenPipeError,ConnectionResetError):pass  # Browser cancelled a download.
            def do_POST(self):
                if (not self.valid_host() or self.path!='/api/compare' or
                    not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token)):
                    self.send(403,b'{"error":"Open this page from the interface."}');return
                origin=self.headers.get('Origin')
                if origin and origin!=f'http://127.0.0.1:{self.server.server_port}':self.send(403,b'{}');return
                try:
                    length=int(self.headers.get('Content-Length','0'))
                    if not 0<length<=192*1024*1024:raise ValueError('Upload limit is 192 MiB total.')
                    if not lock.acquire(blocking=False):self.send(409,b'{"error":"A comparison is already running."}');return
                    try:
                        from .field_comparison import compare_uploads
                        result=compare_uploads(json.loads(self.rfile.read(length)))
                    finally:lock.release()
                    self.send(200,json.dumps(result,allow_nan=False).encode('utf8'))
                except Exception as error:
                    self.send(400,json.dumps(dict(error=str(error))).encode('utf8'))
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=True
        self.url=f'http://127.0.0.1:{self.server.server_port}/#token={token}'
        self.course_url=f'http://127.0.0.1:{self.server.server_port}/course/instructions.html'
        self.course_url=f'http://127.0.0.1:{self.server.server_port}/course/instructions.html'
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def close(self):
        if getattr(self,'_closed',False):return
        self._closed=True
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=2)

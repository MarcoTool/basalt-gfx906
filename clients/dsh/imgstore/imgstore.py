#!/usr/bin/env python3
"""imgstore: content-addressed image store next to Basalt.

imgproxy uploads each new screenshot once (PUT /img/<sha256>.<ext>) and then sends Basalt the file path instead of
the base64 bytes, so a long conversation never has to drop old screenshots (dropping one rewrites the start of the
prompt and invalidates the prefix cache). Basalt reads the path itself.

Only addresses in IMGSTORE_ALLOW may read or write. The body must hash to the name. Files not uploaded or
checked (HEAD) for IMGSTORE_KEEP_DAYS days are pruned; both refresh the mtime. When the store holds IMGSTORE_MAX_GB,
new uploads get 507 (imgproxy then sends that image as base64). Standard library only.

Environment:
  IMGSTORE_DIR        storage directory (default /var/lib/imgstore)
  IMGSTORE_HOST       bind address (default 0.0.0.0)
  IMGSTORE_PORT       port (default 8081)
  IMGSTORE_ALLOW      comma-separated client IPs allowed to HEAD/PUT (default 127.0.0.1)
  IMGSTORE_KEEP_DAYS  prune files not uploaded or checked for this many days (default 30)
  IMGSTORE_MAX_GB     total size of the store; uploads past it get 507 (default 20)
"""
import hashlib, os, re, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.environ.get("IMGSTORE_DIR", "/var/lib/imgstore")
HOST = os.environ.get("IMGSTORE_HOST", "0.0.0.0")
PORT = int(os.environ.get("IMGSTORE_PORT", "8081"))
ALLOW = {a.strip() for a in os.environ.get("IMGSTORE_ALLOW", "127.0.0.1").split(",") if a.strip()}
MAX_BYTES = 32 << 20
KEEP_DAYS = float(os.environ.get("IMGSTORE_KEEP_DAYS", "30"))
MAX_TOTAL = int(float(os.environ.get("IMGSTORE_MAX_GB", "20")) * (1 << 30))
store_lock = threading.Lock()                       # serializes scan, prune, HEAD refresh and each upload's write
total = 0                                           # bytes in ROOT; read and written only under store_lock


def scan():
    """Recount the store. Caller holds store_lock."""
    global total
    n = 0
    for e in os.scandir(ROOT):
        if e.is_file() and ".tmp" not in e.name:
            n += e.stat().st_size
    total = n
NAME = re.compile(r"^/img/([0-9a-f]{64})\.(png|jpg|jpeg|webp|gif)$")


def prune():
    while True:
        cut = time.time() - KEEP_DAYS * 86400
        try:
            with store_lock:
                for n in os.listdir(ROOT):
                    p = os.path.join(ROOT, n)
                    if os.path.isfile(p) and os.path.getmtime(p) < cut:
                        os.remove(p)
                scan()
        except Exception:
            pass
        time.sleep(3600)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def target(self):
        if self.client_address[0] not in ALLOW:
            self.reply(403, b"forbidden\n")
            return None
        m = NAME.match(self.path)
        if not m:
            self.reply(404, b"not found\n")
            return None
        return m, os.path.join(ROOT, f"{m.group(1)}.{m.group(2)}")

    def do_HEAD(self):
        t = self.target()
        if not t:
            return
        with store_lock:
            found = os.path.isfile(t[1])
            if found:
                os.utime(t[1])
        self.reply(200 if found else 404)

    def do_PUT(self):
        t = self.target()
        if not t:
            return
        m, path = t
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BYTES:
            return self.reply(413, b"size\n")
        data = self.rfile.read(n)
        if hashlib.sha256(data).hexdigest() != m.group(1):
            return self.reply(400, b"sha256 mismatch\n")
        global total
        full = False
        with store_lock:                            # existence check, quota and write as one step
            if os.path.isfile(path):
                os.utime(path)                      # a repeated upload counts as use, like HEAD
            elif total + len(data) > MAX_TOTAL:
                full = True
            else:
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
                total += len(data)
        if full:
            return self.reply(507, b"store full\n")
        self.reply(201, (path + "\n").encode())


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    with store_lock:
        scan()
    threading.Thread(target=prune, daemon=True).start()
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()

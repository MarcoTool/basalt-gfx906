#!/usr/bin/env python3
"""imgproxy: a small OpenAI-compatible relay between dsh and the gateway in front of Basalt.

    dsh -> imgproxy (loopback) -> OpenAI-compatible gateway or Basalt -> Basalt

dsh resends every retained screenshot as base64 on every request and, once its image budget is exceeded, replaces
the oldest ones with a text placeholder. The oldest screenshots sit near the start of the conversation, so each
replacement changes the prompt prefix and the server has to prefill the whole conversation again.

With this relay dsh keeps every screenshot (its image budget is raised in the profile) and:

  * Models whose name contains one of --path-models (default "deepseek"): each data: image is uploaded once to
    imgstore and replaced by its file path on the server. Basalt reads the path itself and, under the default store
    directory, keys the image by its file name and reads it only when its embedding is not yet in
    BASALT_VISION_STORE. Every image is kept, so the prefix never
    changes; old images only leave when dsh compacts the conversation. --keep-paths N keeps only the newest N
    images and turns older ones into text (0, the default, keeps all).
  * Other models: base64 is kept, and the relay drops the oldest images itself in whole steps of --step once --keep
    images are present, so their prefix only changes once per --step images.

Responses, including SSE streams, are relayed chunk by chunk. Standard library only.
"""
import argparse, base64, hashlib, http.client, json, os, tempfile, threading, time, urllib.error, urllib.parse, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler


def env(name, default):
    return os.environ.get(name, default)


def parse_args():
    ap = argparse.ArgumentParser(description="dsh screenshot relay for Basalt (see clients/dsh/README.md)")
    ap.add_argument("--listen", default=env("IMGPROXY_LISTEN", "127.0.0.1:8082"),
                    help="HOST:PORT to listen on (env IMGPROXY_LISTEN, default 127.0.0.1:8082)")
    ap.add_argument("--upstream", default=env("IMGPROXY_UPSTREAM", ""),
                    help="http://HOST:PORT of the OpenAI-compatible gateway or Basalt itself (env IMGPROXY_UPSTREAM)")
    ap.add_argument("--store-url", default=env("IMGPROXY_STORE_URL", ""),
                    help="imgstore base URL ending in /img/, e.g. http://server:8081/img/ (env IMGPROXY_STORE_URL)")
    ap.add_argument("--store-dir", default=env("IMGPROXY_STORE_DIR", "/var/lib/imgstore/"),
                    help="the same directory as seen by Basalt on the server (env IMGPROXY_STORE_DIR)")
    ap.add_argument("--path-models", default=env("IMGPROXY_PATH_MODELS", "deepseek"),
                    help="comma-separated substrings of model names whose images are sent as paths "
                         "(env IMGPROXY_PATH_MODELS, default deepseek)")
    ap.add_argument("--keep-paths", type=int, default=int(env("IMGPROXY_KEEP_DS", "0")),
                    help="path models: keep only the newest N images, 0 = keep all (env IMGPROXY_KEEP_DS)")
    ap.add_argument("--keep", type=int, default=int(env("IMGPROXY_KEEP", "40")),
                    help="other models: start dropping once this many images are present (env IMGPROXY_KEEP)")
    ap.add_argument("--step", type=int, default=int(env("IMGPROXY_STEP", "30")),
                    help="other models: drop the oldest images in steps of this many (env IMGPROXY_STEP)")
    ap.add_argument("--timeout", type=float, default=float(env("IMGPROXY_TIMEOUT", "3600")),
                    help="upstream socket timeout in seconds (env IMGPROXY_TIMEOUT)")
    ap.add_argument("--max-body-mib", type=int, default=int(env("IMGPROXY_MAX_BODY_MIB", "4096")),
                    help="largest request body accepted, MiB; larger ones get 413 (env IMGPROXY_MAX_BODY_MIB, "
                         "default 4096; base64 makes a body about 4/3 of dsh's maxRequestImageBytes)")
    ap.add_argument("--log", default=env("IMGPROXY_LOG", os.path.join(tempfile.gettempdir(), "imgproxy.log")),
                    help="log file (env IMGPROXY_LOG, default imgproxy.log in the system temp directory)")
    a = ap.parse_args()
    if not a.upstream or not a.store_url:
        ap.error("--upstream and --store-url are required (or IMGPROXY_UPSTREAM and IMGPROXY_STORE_URL)")
    u = urllib.parse.urlsplit(a.upstream)
    if u.scheme != "http" or not u.hostname:
        ap.error("--upstream must be http://HOST[:PORT]")
    a.up_host, a.up_port = u.hostname, u.port or 80
    host, _, port = a.listen.rpartition(":")
    a.listen_addr = (host or "127.0.0.1", int(port))
    if not a.store_url.endswith("/"):
        a.store_url += "/"
    if not a.store_dir.endswith("/"):
        a.store_dir += "/"
    a.path_models = [m.strip().lower() for m in a.path_models.split(",") if m.strip()]
    return a


A = None
EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif"}
PLACEHOLDER = "[an earlier screenshot was omitted]"

known = {}                               # sha1(data url) -> (server path, sha256 of the bytes)
lock = threading.Lock()


def log(msg):
    try:
        with open(A.log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def store_path(url):
    """(server path, sha256) of one data: URL, uploading it the first time; None when it is not a base64 image."""
    key = hashlib.sha1(url.encode("ascii", "ignore")).hexdigest()
    with lock:
        if key in known:
            return known[key]
    head, _, b64 = url.partition(",")
    ext = EXT.get(head[5:].split(";")[0].lower())
    if not ext or ";base64" not in head:
        return None
    data = base64.b64decode(b64)
    sha = hashlib.sha256(data).hexdigest()
    name = f"{sha}.{ext}"
    try:
        urllib.request.urlopen(urllib.request.Request(A.store_url + name, method="HEAD"), timeout=10)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        urllib.request.urlopen(urllib.request.Request(A.store_url + name, data=data, method="PUT"), timeout=60)
        log(f"uploaded {name} {len(data)} B")
    with lock:
        known[key] = (A.store_dir + name, sha)
        return known[key]


def image_parts(node, out):
    """Every image_url part, in prompt order."""
    if isinstance(node, dict):
        if node.get("type") == "image_url" and isinstance(node.get("image_url"), dict):
            out.append(node)
        for v in node.values():
            image_parts(v, out)
    elif isinstance(node, list):
        for v in node:
            image_parts(v, out)
    return out


def to_text(part):
    part.clear()
    part.update({"type": "text", "text": PLACEHOLDER})


def rewrite(body):
    req = json.loads(body)
    parts = image_parts(req.get("messages", []), [])
    if not parts:
        return body
    model = str(req.get("model", "")).lower()
    if any(m in model for m in A.path_models):
        # all but the newest --keep-paths images become text, decided by position only, so the same history always
        # rewrites the same way; only the kept ones are decoded and uploaded
        cut = max(0, len(parts) - A.keep_paths) if A.keep_paths > 0 else 0
        for p in parts[:cut]:
            to_text(p)
        n = 0
        for p in parts[cut:]:
            url = p["image_url"].get("url", "")
            got = store_path(url) if url.startswith("data:") else None
            if got:
                p["image_url"]["url"] = got[0]
                n += 1
        log(f"{model}: {len(parts)} images, {n} kept as paths, {cut} as text, in {len(body) >> 10} KiB")
    else:
        live = [p for p in parts if p["image_url"].get("url", "").startswith("data:")]
        drop = 0 if len(live) < A.keep else ((len(live) - A.keep) // A.step + 1) * A.step
        drop = min(drop, max(0, len(live) - 1))
        for p in live[:drop]:
            to_text(p)
        log(f"{model}: {len(live)} images, dropped oldest {drop}")
    return json.dumps(req, ensure_ascii=False).encode("utf-8")


HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection", "content-length", "host"}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def refuse(self, code, msg):
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(msg)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(msg)
        self.close_connection = True
        log(f"refused {code}: {msg.decode().strip()}")

    def relay(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            return self.refuse(411, b"chunked request bodies are not supported; send Content-Length\n")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.refuse(400, b"bad Content-Length\n")
        if n < 0 or n > A.max_body_mib << 20:
            return self.refuse(413, f"request body over {A.max_body_mib} MiB\n".encode())
        body = self.rfile.read(n) if n else b""
        if body and self.command == "POST" and self.path.rstrip("/").endswith("/chat/completions"):
            try:
                t0 = time.perf_counter()
                body = rewrite(body)
                log(f"rewrite {1000 * (time.perf_counter() - t0):.0f} ms, out {len(body) >> 10} KiB")
            except Exception as e:
                log(f"rewrite failed, sending as is: {e!r}")
        up = http.client.HTTPConnection(A.up_host, A.up_port, timeout=A.timeout)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        hdrs["Content-Length"] = str(len(body))
        try:
            up.request(self.command, self.path, body=body if body else None, headers=hdrs)
            r = up.getresponse()
        except Exception as e:
            msg = json.dumps({"error": {"message": f"imgproxy: upstream failed: {e}"}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        self.send_response(r.status, r.reason)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if r.status in (204, 304) or 100 <= r.status < 200:
            self.end_headers()                      # no body allowed: no transfer encoding, no chunks
            up.close()
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            log("client went away; closing upstream")   # closing the upstream connection cancels the request
        finally:
            up.close()

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = relay


if __name__ == "__main__":
    A = parse_args()
    log(f"listening on {A.listen_addr[0]}:{A.listen_addr[1]} -> {A.up_host}:{A.up_port}")
    ThreadingHTTPServer(A.listen_addr, H).serve_forever()

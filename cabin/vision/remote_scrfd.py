"""Optional detector over a private Unix socket forwarded by SSH. No disk frames."""
import io
import os
import sys
from dataclasses import asdict
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from .scrfd import Face


class RemoteDetector:
    def __init__(self, url):
        if not url.startswith("unix:///"):
            raise ValueError("SCRFD_URL requires a private unix:/// socket")
        self.client = httpx.Client(transport=httpx.HTTPTransport(uds=url[7:]), timeout=1.25)
        self.fallback = None

    def detect(self, rgb):
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=88)
        try:
            r = self.client.post("http://local/detect", content=buf.getvalue())
            r.raise_for_status()
            return [Face(tuple(f["box"]), float(f["score"]), [tuple(p) for p in f["kps"]]) for f in r.json()]
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            if self.fallback is None:
                from .scrfd_onnx import ScrfdOnnx
                self.fallback = ScrfdOnnx()
            return self.fallback.detect(rgb)

    def close(self):
        self.client.close()
        if self.fallback is not None:
            self.fallback.close()


def serve(socket):
    import uvicorn
    from fastapi import FastAPI, Request, HTTPException
    from .scrfd_onnx import ScrfdOnnx

    path = Path(socket)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    os.umask(0o077)
    detector = ScrfdOnnx()
    if detector.provider != "CUDAExecutionProvider":
        raise RuntimeError("Remote detector requires CUDA")
    app = FastAPI(openapi_url=None)

    @app.post("/detect")
    async def detect(request: Request):
        if not 0 < int(request.headers.get("content-length", "0")) <= 4_000_000:
            raise HTTPException(413)
        try:
            with Image.open(io.BytesIO(await request.body()), formats=["JPEG"]) as image:
                if image.width * image.height > 9_000_000:
                    raise HTTPException(413)
                rgb = np.asarray(image.convert("RGB"))
        except OSError:
            raise HTTPException(400) from None
        return [asdict(f) for f in detector.detect(rgb)]

    import socket as net
    with net.socket(net.AF_UNIX) as sock:
        sock.bind(str(path))
        try:
            sock.listen(4)
            uvicorn.Server(uvicorn.Config(app, access_log=False)).run(sockets=[sock])
        finally:
            detector.close()
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    serve(sys.argv[1])

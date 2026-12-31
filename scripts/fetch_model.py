"""Install the approved, release-pinned model beside its manifest."""

from contextlib import closing
from hashlib import sha256
from http.client import HTTPSConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit

from krishimitra.inference import MANIFEST, MAX_MODEL_BYTES, read_manifest

DOWNLOAD_HOSTS = {
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 2


def fetch_model(path: Path = MANIFEST) -> None:
    meta = read_manifest(path)
    download_url = meta.download_url
    for redirects in range(MAX_REDIRECTS + 1):
        url = urlsplit(download_url)
        host = url.netloc.lower()
        if url.scheme != "https" or host not in DOWNLOAD_HOSTS:
            raise ValueError("Untrusted download URL")
        request_path = url.path or "/"
        if url.query:
            request_path += "?" + url.query
        with closing(HTTPSConnection(host, timeout=30)) as connection:
            connection.request("GET", request_path)
            with closing(connection.getresponse()) as response:
                if response.status in REDIRECT_STATUSES:
                    location = response.getheader("Location")
                    if not location or redirects == MAX_REDIRECTS:
                        raise ValueError("Invalid download redirect")
                    download_url = urljoin(download_url, location)
                    continue
                if response.status != 200:
                    raise ValueError("Download failed")
                with TemporaryDirectory(dir=path.parent) as directory:
                    staged = Path(directory) / meta.model_file
                    digest = sha256()
                    with staged.open("wb") as stream:
                        while chunk := response.read(1024 * 1024):
                            if stream.tell() + len(chunk) > MAX_MODEL_BYTES:
                                raise ValueError("Model too large")
                            digest.update(chunk)
                            stream.write(chunk)
                    if digest.hexdigest() != meta.sha256:
                        raise ValueError("Digest mismatch")
                    staged.replace(path.with_name(meta.model_file))
                return


if __name__ == "__main__":
    try:
        fetch_model()
    except Exception:
        raise SystemExit("Model fetch failed. Check the approved manifest and artifact.") from None

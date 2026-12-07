import gzip
import tarfile
from contextlib import closing, contextmanager
from zipfile import ZipFile


class _ArchiveParts:
    """Supply the two consecutive pieces of the compressed TAR as one stream."""

    def __init__(self, archive):
        self.archive = archive
        self.names = iter(f"Baxter_Dataset/Baxter_Dataset.tar.gz.{suffix}" for suffix in ("aa", "ab"))
        self.file = None

    def read(self, size):
        remaining = size
        chunks = []
        while remaining:
            if self.file is None:
                name = next(self.names, None)
                if name is None:
                    break
                self.file = self.archive.open(name)
            chunk = self.file.read(remaining)
            if not chunk:
                self.close()
                continue
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


@contextmanager
def open_baxter_tar(archive_path):
    """Read the archive without unpacking either of its compressed parts."""
    with (
        ZipFile(archive_path) as archive,
        closing(_ArchiveParts(archive)) as parts,
        gzip.GzipFile(fileobj=parts) as stream,
        tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar,
    ):
        yield tar

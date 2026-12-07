import hashlib
import json
from pathlib import Path


def source_identity(path):
    """Identify a source by name, byte size and modification time."""
    path = Path(path)
    stat = path.stat()
    return {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_json(path, data):
    '''
    Write a new JSON file, refusing to replace an existing file.
    '''
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def file_digest(path):
    '''
    Hash file contents to detect changes after experiment preparation.
    '''
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



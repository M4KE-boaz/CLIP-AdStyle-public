"""Bounded ZIP inventory and CRC auditing without extraction."""
from collections import Counter
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile
import zlib

MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 30 * 1024 * 1024 * 1024
MAX_ENTRIES = 100_000


def safe_member_path(name: str) -> PurePosixPath:
    """Reject ambiguous/path-escaping ZIP names before using filesystem APIs."""
    path = PurePosixPath(name)
    if (not name or '\\' in name or '\x00' in name or path.is_absolute()
            or '..' in path.parts or re.match(r'^[A-Za-z]:', name)
            or path == PurePosixPath('.')):
        raise ValueError(f'unsafe ZIP path: {name!r}')
    return path


def inspect_archive(path, *, check_crc=True, max_member_bytes=MAX_MEMBER_BYTES,
                    max_total_bytes=MAX_TOTAL_BYTES, max_entries=MAX_ENTRIES):
    """Return a JSON-compatible report; invalid archives never raise for corruption."""
    path = Path(path)
    report = dict(archive=str(path), status='valid', png_count=0, entries=[],
                  duplicate_ids=[], duplicate_paths=[], errors=[], crc_checked=False,
                  total_uncompressed_bytes=0)
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > max_entries:
                raise ValueError(f'entry_limit_exceeded: {len(infos)}')
            identifiers = []
            paths = []
            for info in infos:
                reason = None
                try:
                    member = safe_member_path(info.filename)
                    mode = info.external_attr >> 16
                    if stat.S_ISLNK(mode):
                        raise ValueError('symlink_member')
                    if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
                        raise ValueError('special_file_member')
                    if info.flag_bits & 1:
                        raise ValueError('encrypted_member')
                    if info.file_size > max_member_bytes:
                        raise ValueError('member_size_limit')
                    if info.file_size > 1024 * 1024 and info.file_size / max(info.compress_size, 1) > 1000:
                        raise ValueError('compression_ratio_limit')
                except ValueError as exc:
                    reason = str(exc)
                    member = PurePosixPath(info.filename)
                    report['errors'].append(f'{info.filename}: {reason}')
                report['total_uncompressed_bytes'] += info.file_size
                image_id = None
                if not info.is_dir() and member.suffix.lower() == '.png':
                    image_id = f'bg60k/{member.stem}'
                    identifiers.append(image_id)
                    report['png_count'] += 1
                paths.append(info.filename)
                report['entries'].append(dict(path=info.filename, image_id=image_id,
                    compressed_bytes=info.compress_size, uncompressed_bytes=info.file_size,
                    is_directory=info.is_dir(), error=reason))
            report['duplicate_ids'] = sorted(k for k, count in Counter(identifiers).items() if count > 1)
            report['duplicate_paths'] = sorted(k for k, count in Counter(paths).items() if count > 1)
            if report['duplicate_paths']:
                report['errors'].append('duplicate_member_paths')
            if report['total_uncompressed_bytes'] > max_total_bytes:
                report['errors'].append('total_size_limit')
            # Do not decompress an unsafe/oversized archive merely to check CRC.
            if check_crc and not report['errors']:
                bad = archive.testzip()
                report['crc_checked'] = True
                if bad:
                    report['errors'].append(f'crc_failure: {bad}')
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, zlib.error) as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    if report['errors']:
        report['status'] = 'invalid'
    return report

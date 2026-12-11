"""Small filesystem primitives shared by runtime writers and installers."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import os
import math
from pathlib import Path
import tempfile

_UNCHECKED = object()


def check_output_directory(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.cff-write-check-', dir=folder)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(b'ChildFaceFinder output check')
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        Path(name).unlink()


def file_snapshot(path):
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return None


@contextmanager
def atomic_path(target, *, expected=_UNCHECKED, cancel=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix='.' + target.name + '.', suffix='.tmp', dir=target.parent)
    os.close(handle)
    temp = Path(name)
    try:
        yield temp
        with temp.open('r+b') as stream:
            stream.flush()
            os.fsync(stream.fileno())
        if cancel:
            cancel()
        if expected is not _UNCHECKED and file_snapshot(target) != expected:
            raise RuntimeError(f'Файл изменён другим процессом; запись пропущена: {target}')
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def _windows_exclusive_lock(path):
    # A single kernel operation acquires the exclusive handle AND requests
    # deletion on close. No unlock/close/unlink race, including on SMB.
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    # GENERIC_READ | GENERIC_WRITE | DELETE, no sharing, OPEN_ALWAYS,
    # FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_NORMAL.
    handle = create(str(path), 0xC0010000, 0, None, 4, 0x04000080, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (32, 33, 303):  # sharing/lock violation or delete pending
            raise RuntimeError(f'Уже выполняется другая операция: {path.parent}')
        if error == 5:
            raise RuntimeError(f'Нет доступа к блокировке (возможно, уже выполняется другая операция): {path}') from ctypes.WinError(error)
        raise ctypes.WinError(error)
    try:
        yield
    finally:
        if not close(handle):
            raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def exclusive_lock(path):
    """OS-owned exclusive lock; remove its file without unlocking a live writer."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        with _windows_exclusive_lock(path):
            yield
        return

    import fcntl
    # A contender could open the previous inode just before it is unlinked.
    # Validate that the locked inode is still the one at the public path.
    # Unlink only while holding its lock, after the protected work is finished.
    while True:
        with path.open('a+b') as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f'Уже выполняется другая операция: {path.parent}') from exc
            try:
                try:
                    current = path.stat()
                except FileNotFoundError:
                    continue
                if not os.path.samestat(os.fstat(stream.fileno()), current):
                    continue
                try:
                    yield
                finally:
                    try:
                        if os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                            path.unlink()
                    except OSError:
                        pass
                return
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def guarded_run(function):
    @wraps(function)
    def wrapped(self, references_dir, photos_dir, output_csv):
        photos_dir = Path(photos_dir).expanduser().resolve()
        references_dir = Path(references_dir).expanduser().resolve() if references_dir is not None else None
        workflow = getattr(self.settings, 'workflow', None)
        if workflow is not None and workflow.output != 'csv':
            output_csv = None
        else:
            output_csv = Path(output_csv).expanduser().resolve() if output_csv is not None else None
        if not photos_dir.is_dir():
            raise ValueError('Папка фотографий не существует')
        if references_dir is not None and not references_dir.is_dir():
            raise ValueError('Папка эталонов не существует')
        if workflow is not None:
            workflow.validate(references_dir, photos_dir, output_csv)
        elif output_csv is None or output_csv.suffix.casefold() != '.csv':
            raise ValueError('Файл результата должен иметь расширение .csv')
        if self.cancel_event.is_set():
            # Use the application's cancellation exception without circular imports.
            self._check_cancel()
        for name, low, high in [('match_threshold', .01, 1), ('ambiguity_margin', 0, 1),
                                ('detector_threshold', .01, 1)]:
            value = getattr(self.settings, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'Некорректная настройка {name}: {value}')
        for name in ('decode_workers', 'inference_workers'):
            value = getattr(self.settings, name, 1)
            if not isinstance(value, int) or not 1 <= value <= 32:
                raise ValueError(f'Некорректное число потоков {name}: {value}')
        outputs = [output_csv] + [output_csv.with_name(output_csv.stem + suffix + '.csv')
                                 for suffix in ('_rejected', '_review', '_best', '_unconfirmed')] if output_csv is not None else []
        with ExitStack() as stack:
            stack.enter_context(exclusive_lock(photos_dir / '.ChildFaceFinder.lock'))
            if workflow is not None and workflow.output == 'folders':
                check_output_directory(workflow.destination)
                stack.enter_context(exclusive_lock(Path(workflow.destination) / '.ChildFaceFinder.lock'))
            for folder in {p.parent for p in outputs}:
                check_output_directory(folder)
            for path in sorted(outputs, key=str):
                stack.enter_context(exclusive_lock(path.with_name('.' + path.name + '.cff.lock')))
            return function(self, references_dir, photos_dir, output_csv)
    return wrapped

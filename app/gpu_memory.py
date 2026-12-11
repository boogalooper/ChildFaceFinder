"""Shared CUDA arena budget and adaptive admission for a single FaceEngine."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from time import monotonic

MIB = 1024 ** 2
CUDA = 'CUDAExecutionProvider'
# ArcFace has a dynamic batch; the other three models process one crop at a time.
MODEL_WEIGHTS = {'detection': 20, 'recognition': 60, 'landmark_2d_106': 10, 'landmark_3d_68': 10}
RECOVERY_SECONDS = 30
RECOVERY_SUCCESSES = 24


class GpuExecutionError(RuntimeError):
    """Fatal GPU failure: never publish incomplete recognition results."""


def is_memory_error(exc):
    text = str(exc).casefold()
    return any(s in text for s in (
        'out of memory', 'cudaerrormemoryallocation', 'cuda_error_out_of_memory',
        'cudnn_status_alloc_failed', 'cublas_status_alloc_failed',
        'failed to allocate memory', 'failed to allocate buffer',
        'failed to allocate requested buffer', 'bfcarena', 'not enough memory',
        'cuda failure 2:', 'cuda error 2:', 'memory allocation failed'))


def is_cuda_error(exc):
    text = str(exc).casefold()
    return is_memory_error(exc) or any(s in text for s in (
        'cuda failure', 'cuda error', 'cudaerror', 'cuda_error_',
        'cudnn_status_', 'cublas_status_', 'cudnn failure', 'cublas failure',
        'illegal memory access', 'device-side assert', 'unspecified launch failure'))


def memory_snapshot():
    """Optional driver telemetry in MiB. Do not guess GPU mapping on multi-GPU PCs."""
    exe = shutil.which('nvidia-smi')
    if not exe and os.name == 'nt':
        from pathlib import Path
        for folder in (Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32',
                       Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA Corporation' / 'NVSMI'):
            candidate = folder / 'nvidia-smi.exe'
            if candidate.is_file():
                exe = str(candidate)
                break
    if not exe:
        return None
    args = [exe, '--query-gpu=memory.total,memory.free', '--format=csv,noheader,nounits']
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        device = visible.split(',')[0].strip()
        if not (device.isdigit() or device.startswith('GPU-')):
            return None
        args += ['-i', device]
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=2,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        if len(rows) != 1:
            return None
        total, free = map(int, rows[0].split(','))
        return (total, free) if 0 <= free <= total and total > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class GpuBudget:
    def __init__(self, workers, budget_gib, enabled, log, check_cancel, probe=memory_snapshot):
        self.enabled = bool(enabled)
        self.log, self.check_cancel, self.probe = log, check_cancel, probe
        self.requested = max(1, int(workers))
        self.condition = threading.Condition()
        self.active = 0
        self.failure = None
        self.limit = self.requested
        if self.enabled and not 4 <= int(budget_gib) <= 64:
            raise ValueError("Бюджет CUDA arena должен быть от 4 до 64 ГиБ")
        self.budget_mib = int(budget_gib) * 1024
        self.telemetry = None
        self.last_probe = monotonic()
        self.batch_limit = None
        self.batch_ceiling = 1
        self.successes = self.oom_count = 0
        self.last_pressure = monotonic()
        self.last_recovery = None
        self.recovery_delay = RECOVERY_SECONDS
        self.peak_used_mib = None
        self.lowest_limit = self.requested
        self.capacity = self.requested
        if self.enabled:
            self.telemetry = self.probe()
            if self.telemetry is not None:
                total, free = self.telemetry
                self.budget_mib = min(self.budget_mib, free - 1024)
                if self.budget_mib < 2048:
                    raise GpuExecutionError(f'Недостаточно свободной VRAM ({free} МиБ). Освободите видеопамять и повторите запуск.')
                log(f'VRAM перед запуском: свободно {free} из {total} МиБ')
            else:
                log('VRAM: телеметрия недоступна, используются консервативные ограничения.')
            self.limit = min(self.requested, 4, max(1, self.budget_mib // 2048))
            self.capacity = self.limit
            self.lowest_limit = self.limit
            if self.telemetry is not None:
                self._record_sample(self.telemetry)
            allocation = ', '.join(f'{name}={self.allocation_mib(name)}' for name in MODEL_WEIGHTS)
            log(f'VRAM: бюджет CUDA arena {self.budget_mib} МиБ; {allocation}; GPU-потоки {self.limit}/{self.requested}.')

    def allocation_mib(self, role):
        return self.budget_mib * MODEL_WEIGHTS[role] // 100

    def providers(self, role='recognition'):
        if not self.enabled:
            return [CUDA]
        return [(CUDA, {'device_id': '0', 'gpu_mem_limit': str(self.allocation_mib(role) * MIB),
                        'arena_extend_strategy': 'kSameAsRequested',
                        'cudnn_conv_algo_search': 'HEURISTIC', 'cudnn_conv_use_max_workspace': '0',
                        'do_copy_in_default_stream': '1'})]

    def _record_sample(self, value):
        self.telemetry = value
        used = value[0] - value[1]
        self.peak_used_mib = max(self.peak_used_mib or 0, used)

    def _pressure_locked(self):
        now = monotonic()
        if self.last_recovery is not None and now - self.last_recovery < self.recovery_delay:
            self.recovery_delay = min(300, self.recovery_delay * 2)
        self.last_recovery = None
        self.last_pressure = now
        self.successes = 0

    def _reduce_locked(self, reason):
        self._pressure_locked()
        old = self.limit
        self.limit = max(1, self.limit // 2)
        self.lowest_limit = min(self.lowest_limit, self.limit)
        if self.limit != old:
            self.log(f'VRAM: {reason}; GPU-потоки {old}->{self.limit}.')
        self.condition.notify_all()

    def current_batch(self, requested):
        with self.condition:
            self.batch_ceiling = max(1, int(requested))
            return min(self.batch_ceiling, self.batch_limit or self.batch_ceiling)

    def reduce_batch(self, size, error=None):
        with self.condition:
            self.oom_count += 1
            # Batch OOM first reduces ArcFace's workload, not SCRFD/landmarks.
            # Repeated pressure at an already reduced batch also limits admission.
            repeated = self.batch_limit is not None
            self._pressure_locked()
            if self.batch_limit is None or size < self.batch_limit:
                self.batch_limit = size
                self.log(f'VRAM: размер батча ArcFace уменьшен до {size}.')
            if error is not None:
                self.log(f'VRAM: OOM ArcFace: {str(error)[:500]}')
            if repeated:
                self._reduce_locked('повторная нехватка памяти ArcFace')

    def _success_locked(self):
        if not self.enabled:
            return
        self.successes += 1
        now = monotonic()
        if (self.successes < RECOVERY_SUCCESSES or now - self.last_pressure < self.recovery_delay
                or (self.telemetry is not None and self.telemetry[1] < 2048)):
            return
        if self.limit < self.capacity:
            old = self.limit
            self.limit += 1
            self.log(f'VRAM: стабильная нагрузка; GPU-потоки {old}->{self.limit}.')
        elif self.batch_limit is not None and self.batch_limit < self.batch_ceiling:
            old = self.batch_limit
            self.batch_limit = min(self.batch_ceiling, old * 2)
            self.log(f'VRAM: стабильная нагрузка; батч ArcFace {old}->{self.batch_limit}.')
        else:
            return
        self.successes = 0
        self.last_pressure = self.last_recovery = now
        self.condition.notify_all()

    def report(self, stage):
        if not self.enabled:
            return
        with self.condition:
            sample = self.probe()
            if sample is not None:
                self._record_sample(sample)
            peak = ('н/д' if self.peak_used_mib is None else f'{self.peak_used_mib} МиБ')
            free = ('н/д' if sample is None else f'{sample[1]} МиБ')
            self.log(f'VRAM {stage}: макс. занято на GPU (по выборкам)={peak}; свободно={free}; '
                     f'OOM={self.oom_count}; потоки={self.limit}/{self.requested}; минимум={self.lowest_limit}; '
                     f'лимит батча ArcFace={self.batch_limit or self.batch_ceiling}.')

    def check_failure(self):
        if self.failure is not None:
            raise GpuExecutionError(self.failure)

    def _acquire(self):
        with self.condition:
            while True:
                self.check_cancel()
                self.check_failure()
                if self.enabled and self.telemetry is not None and monotonic() - self.last_probe >= 5:
                    self.last_probe = monotonic()
                    current = self.probe()
                    if current is None:
                        self.telemetry = None
                    else:
                        self._record_sample(current)
                        if current[1] < 1024:
                            self._reduce_locked(f'свободно {current[1]} МиБ VRAM')
                if self.active < self.limit:
                    self.active += 1
                    return
                self.condition.wait(.1)

    def run(self, fn):
        """Retry a whole observation after a recoverable OOM, not partial output."""
        attempts = 0
        while True:
            self._acquire()
            retry = False
            try:
                result = fn()
                with self.condition:
                    self._success_locked()
                return result
            except GpuExecutionError:
                raise
            except Exception as exc:
                if not is_cuda_error(exc):
                    raise
                with self.condition:
                    self.check_failure()
                    memory_error = is_memory_error(exc)
                    if self.enabled and memory_error:
                        self.oom_count += 1
                        self.log(f'VRAM: OOM GPU: {str(exc)[:500]}')
                    if self.enabled and memory_error and attempts < 3:
                        attempts += 1
                        self._reduce_locked('ошибка выделения памяти')
                        self.log(f'VRAM: повтор GPU-операции ({attempts}/3).')
                        retry = True
                    else:
                        self.failure = ('Ошибка CUDA. Результаты не будут перезаписаны. '
                                        'Уменьшите число потоков или освободите VRAM: ' + str(exc))
                        raise GpuExecutionError(self.failure) from exc
            finally:
                with self.condition:
                    self.active -= 1
                    self.condition.notify_all()
            if not retry:
                raise AssertionError('unreachable')

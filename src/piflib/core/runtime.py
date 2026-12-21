"""Process-level concerns of a conversion run: graceful stop and memory budget."""

import logging
import os
import signal

import psutil

logger = logging.getLogger(__name__)


_stop_requested: bool = False


def stop_requested() -> bool:
    """Return whether a graceful stop has been requested."""
    return _stop_requested


def install_signal_handler() -> None:
    """Install a signal handler for graceful shutdown.

    Once SIGUSR2 is received, :func:`stop_requested` returns ``True``.
    The sequential write function will stop after the current work unit completes.
    The parallel write function will stop directly, work units currently in
    progress will be interrupted and will not finish.
    Use ``--signal=USR2@60`` to make SLURM send the signal approximately one
    minute before the job's wall-time limit is reached, but the signal can also
    be sent manually.
    """

    def _signal_handler(signum: int, frame: object) -> None:
        global _stop_requested
        logger.info("SIGUSR2 signal received, requesting stop of computation")
        _stop_requested = True

    logger.info("installing signal handler for SIGUSR2 signal")
    signal.signal(signal.SIGUSR2, _signal_handler)


def slurm_memory_limit_per_worker(n_workers: int) -> int | None:
    """Calculate the memory limit per worker for a SLURM job.

    This is based on the `SLURM_NTASKS_PER_NODE` environment variable.
    It returns the memory limit in bytes, or None if the necessary environment
    variable is not set.
    """
    tasks_per_node = os.environ.get("SLURM_NTASKS_PER_NODE")
    if tasks_per_node is not None:
        return psutil.virtual_memory().total // (int(tasks_per_node) * n_workers)

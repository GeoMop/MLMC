import os
import traceback
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from mlmc.sampling_pool import OneProcessPool, SamplingPool
from mlmc.level_simulation import LevelSimulation, SampleInput


WorkerWorkDir = Callable[[], str | os.PathLike[str]]


def import_distributed() -> Any:
    """
    Import and return the optional ``distributed`` module.
    """
    try:
        import distributed
    except ImportError as exc:
        raise ImportError(
            "SamplingPoolDask requires the optional Dask dependency. "
            "Install MLMC with the 'dask' extra or install 'dask' and 'distributed'."
        ) from exc
    return distributed


def _calculate_on_worker(
    sample_input: SampleInput, level_sim: LevelSimulation, resolve_work_dir: WorkerWorkDir, debug: bool,
) -> Tuple[str, Any, str, float]:
    """Calculate and retain one sample in the executing worker's workspace.

    Workers resolve their own base directory because scratch paths can differ
    across nodes. The normal Dask collection path retains files on the driver,
    which cannot access a worker-local workspace. This wrapper runs the existing
    calculation and retention helpers on the worker and restores its working
    directory before retaining the files.

    Parameters
    ----------
    sample_input
        Prepared sample ID and input passed to calculate_sample.
    level_sim
        Level simulation containing calculation and workspace settings.
    resolve_work_dir
        Zero-argument callable returning the worker's base directory. Sample
        workspaces are created under its ``output`` subdirectory.
    debug
        If True, keep successful sample workspaces in place. Failed sample
        workspaces are retained in the ``failed`` subdirectory.

    Returns
    -------
    tuple
        Sample ID, fine/coarse result, error message, and calculation time.
    """
    if not level_sim.need_sample_workspace:
        return SamplingPool.calculate_sample(sample_input, level_sim)

    output = os.path.join(os.path.abspath(resolve_work_dir()), "output")
    original_cwd = os.getcwd()
    try:
        result = SamplingPool.calculate_sample(sample_input, level_sim, output)
    finally:
        os.chdir(original_cwd)

    sample_id, _, error, _ = result
    if error:
        SamplingPool.move_failed_rm(sample_id, level_sim, output, SamplingPool.FAILED_DIR)
    elif not debug:
        SamplingPool.move_successful_rm(sample_id, level_sim, output, SamplingPool.SEVERAL_SUCCESSFUL_DIR)
    return result


class SamplingPoolDask(OneProcessPool):
    """
    Dask-backed sampling pool.

    The caller owns the Dask client and passes it to the constructor. Samples are
    submitted one by one so the existing MLMC Sampler can adapt target sample
    counts while older futures are still running. Scheduled samples are
    propagated as ``(sample_id, sample_input)`` tuples produced by
    ``LevelSimulation.prepare_samples()``.
    """

    FUTURE_KEY_PREFIX = "mlmc-sample"

    def __init__(self, client: Any, work_dir: Optional[str] = None, debug: bool = False,
                 clean: bool = True, submit_kwargs: Optional[Dict[str, Any]] = None, *,
                 worker_work_dir: Optional[WorkerWorkDir] = None):
        """
        Initialize the pool with an existing Dask client.

        Parameters
        ----------
        client
            dask.distributed.Client instance.
        work_dir : str, optional
            Existing driver working directory. The pool prepares its ``output``
            subdirectory on initialization. Defaults to the current directory.
            Without ``worker_work_dir``, workers also use this directory.
        debug : bool, default=False
            If True, keep successful sample workspaces. Failed workspaces are
            copied to the ``failed`` directory regardless of this setting.
        clean : bool, default=True
            If False, preserve the output directory during initialization and
            keep successful workspaces, as when ``debug`` is True.
        submit_kwargs : dict, optional
            Extra keyword arguments passed to client.submit().
        worker_work_dir : callable, optional
            Serializable zero-argument callable returning a worker-local base
            directory as a string or path-like object. Each worker resolves it
            when executing a sample and uses its ``output`` subdirectory for
            workspace creation and retention. If omitted, workers use the
            driver-provided ``work_dir/output`` and the driver handles retention.
            Supply a driver-local ``work_dir`` when scratch paths differ.
            Workspace-based calculations require separate worker processes
            with one computation thread each.
        """
        super().__init__(work_dir=work_dir, debug=debug or not clean)
        self._worker_work_dir = worker_work_dir
        self._distributed = import_distributed()
        self._client = client
        self._submit_kwargs = {} if submit_kwargs is None else dict(submit_kwargs)
        self._sample_to_future: Dict[str, Tuple[Any, LevelSimulation]] = {}

    def schedule_sample(self, sample_input: SampleInput, level_sim: LevelSimulation) -> None:
        """
        Submit one sample to Dask.

        Parameters
        ----------
        sample_input
            Tuple ``(sample_id, input_value)`` prepared on the master.
        level_sim
            Level simulation containing config, result format, and calculate
            callable.

        Notes
        -----
        Dask task keys are deterministic in ``sample_id``. The submitted worker
        task receives ``sample_input`` unchanged.
        """
        sample_id, *_input_value = sample_input
        if sample_id in self._sample_to_future:
            return

        if self._worker_work_dir is None:
            calculate = SamplingPool.calculate_sample
            workspace_args = (self._output_dir,)
        else:
            calculate = _calculate_on_worker
            workspace_args = (self._worker_work_dir, self._debug)
        future = self._client.submit(
            calculate,
            sample_input,
            level_sim,
            *workspace_args,
            key=self._future_key(sample_id),
            pure=True,
            **self._submit_kwargs
        )
        self._distributed.fire_and_forget(future)
        self._sample_to_future[sample_id] = (future, level_sim)
        self._n_running += 1

    def have_permanent_samples(self, sample_inputs: Iterable[Any]) -> bool:
        """
        Return whether the Dask pool has permanent samples to reconnect.

        Dask tasks are not PBS-like durable jobs in this implementation. If the
        Dask scheduler/workers are stopped with the master, unfinished sample
        inputs remain in storage and must be scheduled again by a new sampler run.
        """
        return False

    def get_finished(self) -> Tuple[Dict[int, list], Dict[int, list], int, list]:
        """
        Collect completed Dask futures without blocking.

        Returns the same tuple shape as ``OneProcessPool.get_finished()``:
        successful samples, failed samples, running count, and runtime stats.
        """
        completed_items = [
            (sample_id, future, level_sim)
            for sample_id, (future, level_sim) in list(self._sample_to_future.items())
            if self._future_done(future)
        ]

        for sample_id, future, level_sim in completed_items:
            self._sample_to_future.pop(sample_id, None)
            result = self._future_result(future, sample_id)
            if self._worker_work_dir is None:
                self._process_result(*result, level_sim)
            else:
                self._record_result(*result, level_sim)
            future.release()

        return super().get_finished()

    @classmethod
    def _future_key(cls, sample_id: str) -> str:
        """
        Return a deterministic Dask task key for one MLMC sample id.
        """
        return "{}-{}".format(cls.FUTURE_KEY_PREFIX, sample_id)

    @staticmethod
    def _future_done(future: Any) -> bool:
        """
        Return whether a Dask future is finished or failed.
        """
        if hasattr(future, "done"):
            return future.done()
        return getattr(future, "status", None) in {"finished", "error"}

    @staticmethod
    def _future_result(future: Any, sample_id: str) -> Tuple[str, Any, str, float]:
        """
        Return a worker result tuple, converting escaped Dask errors to failures.
        """
        try:
            return future.result()
        except Exception:
            err_msg = traceback.format_exc()
            return sample_id, (None, None), err_msg, 0.0

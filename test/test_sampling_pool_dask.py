import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

distributed = pytest.importorskip("distributed")
from distributed import Client, LocalCluster

from mlmc.level_simulation import LevelSimulation
from mlmc.quantity.quantity_spec import QuantitySpec
from mlmc.sample_storage import Memory
from mlmc.sampler import Sampler
from mlmc.sampling_pool_dask import SamplingPoolDask
from mlmc.sim.simulation import Simulation


class DaskSimulation(Simulation):
    need_workspace = False

    def __init__(self, sleep=0.0, fail=False, need_workspace=False):
        self.sleep = sleep
        self.fail = fail
        self.need_workspace = need_workspace

    def level_instance(self, fine_level_params, coarse_level_params):
        config = {
            "fine": {"step": fine_level_params[0]},
            "coarse": {"step": coarse_level_params[0]},
            "sleep": self.sleep,
            "fail": self.fail,
            "res_format": self.result_format(),
        }
        return LevelSimulation(config_dict=config, task_size=0.0, need_sample_workspace=self.need_workspace)

    @staticmethod
    def calculate(config, sample_input):
        seed, = sample_input
        if config["sleep"]:
            time.sleep(config["sleep"])
        if config["fail"]:
            raise RuntimeError("sample failure")

        fine = np.array([float(seed % 1000) + config["fine"]["step"]])
        coarse = np.array([0.0 if config["coarse"]["step"] == 0 else float(seed % 1000)])
        return fine, coarse

    @staticmethod
    def result_format():
        return [QuantitySpec(name="value", unit="1", shape=(1,), times=[0], locations=["0"])]


@pytest.fixture
def dask_client():
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None)
    client = Client(cluster)
    try:
        yield client
    finally:
        client.close()
        cluster.close()


def make_level_simulation(simulation, level_id=0):
    level_sim = simulation.level_instance([0.1], [0])
    level_sim._calculate = simulation.calculate
    level_sim._result_format = simulation.result_format
    level_sim._level_id = level_id
    return level_sim


def collect_until_finished(sampler, timeout=5.0):
    deadline = time.monotonic() + timeout
    n_running = 1
    while n_running > 0 and time.monotonic() < deadline:
        n_running = sampler.ask_sampling_pool_for_samples(timeout=0.05)
        time.sleep(0.01)
    assert n_running == 0


def test_dask_pool_get_finished_is_non_blocking(dask_client):
    pool = SamplingPoolDask(client=dask_client)
    level_sim = make_level_simulation(DaskSimulation(sleep=0.5))

    for sample in level_sim.prepare_samples(["L00_S0000000", "L00_S0000001"]):
        pool.schedule_sample(sample, level_sim)

    start = time.monotonic()
    successful, failed, n_running, n_ops = pool.get_finished()
    elapsed = time.monotonic() - start

    assert elapsed < 0.3
    assert successful == {}
    assert failed == {}
    assert n_running == 2
    assert n_ops == []

    deadline = time.monotonic() + 5
    collected = []
    while n_running > 0 and time.monotonic() < deadline:
        successful, failed, n_running, n_ops = pool.get_finished()
        collected.extend(successful.get(0, []))
        time.sleep(0.01)

    assert n_running == 0
    assert len(collected) == 2
    assert failed == {}


def test_dask_pool_collects_sampler_samples(dask_client):
    storage = Memory()
    pool = SamplingPoolDask(client=dask_client)
    sampler = Sampler(
        sample_storage=storage,
        sampling_pool=pool,
        sim_factory=DaskSimulation(sleep=0.01),
        level_parameters=[[0.1], [0.01]],
    )

    sampler.set_initial_n_samples([4, 2])
    sampler.schedule_samples()
    collect_until_finished(sampler)

    assert np.all(storage.n_finished() == np.array([4, 2]))


def test_dask_pool_supports_adaptive_sample_addition(dask_client):
    storage = Memory()
    pool = SamplingPoolDask(client=dask_client)
    sampler = Sampler(
        sample_storage=storage,
        sampling_pool=pool,
        sim_factory=DaskSimulation(sleep=0.01),
        level_parameters=[[0.1], [0.01]],
    )

    sampler.set_initial_n_samples([2, 2])
    sampler.schedule_samples()

    sampler.process_adding_samples(np.array([6, 4]), sleep=0.01, add_coeff=0.5, timeout=0.05)

    assert np.all(np.array(sampler.l_scheduled_samples()) >= np.array([4, 3]))
    collect_until_finished(sampler)


def test_dask_pool_has_no_permanent_samples(dask_client):
    pool = SamplingPoolDask(client=dask_client)

    assert not pool.have_permanent_samples(["L00_S0000000", "L00_S0000001"])
    assert pool._n_running == 0


def test_dask_pool_reports_failed_samples(dask_client):
    storage = Memory()
    pool = SamplingPoolDask(client=dask_client)
    sampler = Sampler(
        sample_storage=storage,
        sampling_pool=pool,
        sim_factory=DaskSimulation(fail=True),
        level_parameters=[[0.1]],
    )

    sampler.set_initial_n_samples([3])
    sampler.schedule_samples()
    collect_until_finished(sampler)

    assert len(storage._failed[0]) == 3
    assert all("sample failure" in err_msg for _, err_msg in storage._failed[0])


class InlineClient:
    """Exercise Dask submission and collection without sharing cwd across threads."""

    def submit(self, function, *args, **kwargs):
        from concurrent.futures import Future

        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)
        future.release = lambda: None
        return future


@pytest.mark.parametrize(
    ("sample_index", "debug", "clean", "failure", "archive"),
    [
        (0, False, True, None, "several_successful"),
        (5, False, True, None, None),
        (5, True, True, None, ""),
        (5, False, False, None, ""),
        (5, True, True, "calculation", "failed"),
        (5, False, True, "setup", None),
    ],
)
def test_worker_workspace_lifecycle(tmp_path, monkeypatch, sample_index, debug, clean, failure, archive):
    """Resolve, stage, and retain each workspace on its worker and restore its cwd."""

    driver = tmp_path / "driver"
    driver.mkdir()
    worker = tmp_path / "worker"
    output = worker / "output"
    common_file = tmp_path / "common.txt"
    common_file.write_text("input")

    sample_id = f"L00_S{sample_index:07d}"
    sample_dir = output / sample_id
    if failure == "setup":
        output.mkdir(parents=True)
        sample_dir.touch()

    def calculate(config, sample_input):
        assert Path.cwd() == sample_dir
        assert Path("common.txt").read_text() == "input"
        Path("sample.txt").write_text("result")
        if failure == "calculation":
            raise ValueError("original calculation error")
        return 1, 0

    monkeypatch.setattr(distributed, "fire_and_forget", lambda future: None)
    monkeypatch.setenv("MLMC_TEST_WORK_DIR", str(driver))
    pool = SamplingPoolDask(
        InlineClient(), work_dir=str(driver), debug=debug, clean=clean,
        worker_work_dir=lambda: Path(os.environ["MLMC_TEST_WORK_DIR"]),
    )
    monkeypatch.setenv("MLMC_TEST_WORK_DIR", str(worker))
    level = LevelSimulation({}, common_files=[str(common_file)], need_sample_workspace=True)
    level._calculate = calculate
    level._level_id = 0

    original_cwd = Path.cwd()
    pool.schedule_sample((sample_id, 1), level)
    successful, failed, running, _ = pool.get_finished()
    assert Path.cwd() == original_cwd
    assert not list(driver.rglob(sample_id))
    assert running == 0
    if failure is None:
        assert successful == {0: [(sample_id, (1, 0))]}
        assert failed == {}
    else:
        assert successful == {}
        [(failed_id, error)] = failed[0]
        assert failed_id == sample_id
        if failure == "calculation":
            assert "original calculation error" in error
        if failure == "setup":
            assert str(sample_dir) in error

    if archive is None:
        assert not any(path.is_dir() for path in output.rglob(sample_id))
    else:
        retained = output / archive / sample_id
        assert retained.is_dir()
        assert (retained / "sample.txt").is_file()


def test_worker_work_dir_with_dask_process(tmp_path, monkeypatch):
    """Serialize the resolver and run a sample in a separate Dask worker process."""
    driver = tmp_path / "driver"
    driver.mkdir()
    worker = tmp_path / "worker"
    sample_id = "L00_S0000000"
    level = make_level_simulation(DaskSimulation(need_workspace=True))

    # The test conftest adds the package directory, where mlmc/random shadows stdlib random.
    package_dir = Path(__file__).resolve().parents[1] / "mlmc"
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if Path(entry).resolve() != package_dir])
    with LocalCluster(n_workers=1, threads_per_worker=1, processes=True, dashboard_address=None) as cluster:
        with Client(cluster) as client:
            pool = SamplingPoolDask(client, work_dir=str(driver), worker_work_dir=lambda: worker)
            pool.schedule_sample(level.prepare_samples([sample_id])[0], level)
            future, _ = pool._sample_to_future[sample_id]
            future.result(timeout=15)
            successful, failed, running, _ = pool.get_finished()
            assert running == 0
            assert failed == {}
            assert [entry[0] for entry in successful[0]] == [sample_id]

    assert not list(driver.rglob(sample_id))
    assert (worker / "output" / "several_successful" / sample_id).is_dir()

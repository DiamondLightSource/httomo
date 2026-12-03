"""Memory planning and execution must use identical detector padding options."""

import numpy as np
import pytest
from mpi4py import MPI

from httomo.method_wrappers import make_method_wrapper
from httomo.runner.auxiliary_data import AuxiliaryData
from httomo.runner.dataset import DataSetBlock
from httomo_backends.methods_database.query import GpuMemoryRequirement
from ..testing_utils import make_mock_preview_config, make_mock_repo


@pytest.mark.parametrize("padding", [False, True, 0, 7, 100, np.int64(100)])
def test_padding_is_preserved_for_estimation_and_every_block(mocker, padding):
    class FakeModule:
        def FBP3d_tomobar(data, angles, detector_pad=False):
            return data

    mocker.patch(
        "httomo.method_wrappers.generic.import_module", return_value=FakeModule
    )
    mocker.patch("httomo.method_wrappers.generic.gpu_enabled", True)
    repo = make_mock_repo(
        mocker,
        implementation="gpu_cupy",
        memory_gpu=GpuMemoryRequirement(None, "module"),
    )
    query = repo.query.return_value
    query.calculate_memory_bytes.return_value = (1024, 0)
    wrapper = make_method_wrapper(
        repo,
        "httomolibgpu.recon.algorithm",
        "FBP3d_tomobar",
        MPI.COMM_WORLD,
        make_mock_preview_config(mocker),
        detector_pad=padding,
    )
    block = DataSetBlock(
        data=np.ones((3, 1, 2560), np.float32),
        aux_data=AuxiliaryData(angles=np.arange(3.0)),
        slicing_dim=1,
    )
    for _ in range(2):
        wrapper.calculate_max_slices(
            np.dtype("float32"), 1, (3, 2560), np.arange(3.0), 1024**3
        )
        assert query.calculate_memory_bytes.call_args.kwargs["detector_pad"] is padding
        # execute() passes the stored configuration, not its public copy.
        arguments = wrapper._build_kwargs(wrapper._config_params, block)
        assert arguments["detector_pad"] is padding
        assert wrapper.config_params["detector_pad"] is padding
    # In particular, 100 must stay 100 rather than becoming automatic 795.


def test_omitted_padding_uses_backend_default_without_mutating_config(mocker):
    class FakeModule:
        def FBP3d_tomobar(data, angles, detector_pad=False):
            return data

    mocker.patch(
        "httomo.method_wrappers.generic.import_module", return_value=FakeModule
    )
    wrapper = make_method_wrapper(
        make_mock_repo(mocker),
        "httomolibgpu.recon.algorithm",
        "FBP3d_tomobar",
        MPI.COMM_WORLD,
        make_mock_preview_config(mocker),
    )
    block = DataSetBlock(
        data=np.ones((3, 1, 2560), np.float32),
        aux_data=AuxiliaryData(angles=np.arange(3.0)),
        slicing_dim=1,
    )
    assert "detector_pad" not in wrapper._build_kwargs(wrapper.config_params, block)
    assert "detector_pad" not in wrapper.config_params

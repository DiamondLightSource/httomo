import numpy as np
from httomo.block_interfaces import T, Block
from httomo.method_wrappers.generic import GenericMethodWrapper
from httomo.runner.method_wrapper import MethodParameterDictType

from typing import Any, Dict, Optional, Tuple

from httomo_backends.methods_database.query import Pattern
from httomo.runner.gpu_utils import gpumem_cleanup
from httomo.utils import search_max_slices_iterative


class ReconstructionWrapper(GenericMethodWrapper):
    """Wraps reconstruction functions."""

    @classmethod
    def should_select_this_class(cls, module_path: str, method_name: str) -> bool:
        return module_path.endswith(".algorithm")

    def _preprocess_data(self, block: T) -> T:
        assert (
            self.pattern == Pattern.sinogram
        ), "reconstruction methods must be sinogram"
        assert len(block.angles_radians) == block.data.shape[0]
        self._input_shape = block.data.shape
        return super()._preprocess_data(block)

    def _build_kwargs(
        self,
        dict_params: MethodParameterDictType,
        dataset: Optional[Block] = None,
    ) -> Dict[str, Any]:
        assert dataset is not None, "Reconstruction wrappers require a dataset"
        # for recon methods, we assume that the second parameter is the angles in all cases
        assert (
            len(self.parameters) >= 2
        ), "recon methods always take data + angles as the first 2 parameters"
        updated_params = {**dict_params, self.parameters[1]: dataset.angles_radians}
        # The backend owns detector padding. Preserve booleans and explicit
        # integers so execution uses exactly the options seen by its estimator.
        return super()._build_kwargs(updated_params, dataset)

    def _process_return_type(self, ret: Any, input_block: T) -> T:
        if (
            self.module_path == "httomolibgpu.recon.algorithm"
            and self.method_name == "iterative_alignment"
        ):
            if not isinstance(ret, tuple) or len(ret) not in (2, 3):
                raise ValueError(
                    "iterative_alignment must return (volume, shifts[, diagnostics])"
                )
            # Use alignment as reconstruction only. Shifts/diagnostics are not
            # propagated as HTTomo side outputs.
            ret = ret[0]
        return super()._process_return_type(ret, input_block)

    def _calculate_max_slices_iterative(
        self,
        data_dtype: np.dtype,
        slicing_dim: int,
        non_slice_dims_shape: Tuple[int, int],
        angles: np.ndarray,
        available_memory: int,
    ) -> int:
        def get_mem_bytes(current_slices):
            try:
                kwargs = {
                    "angles": angles[0 : non_slice_dims_shape[0]]
                } | self._unwrap_output_ref_values()

                dims_shape = list(non_slice_dims_shape)
                dims_shape.insert(slicing_dim, current_slices)

                memory_bytes = self._query.calculate_memory_bytes_for_slices(
                    dims_shape=tuple(dims_shape),
                    dtype=data_dtype,
                    **kwargs,
                )
                return memory_bytes
            except Exception:
                return 2**64
            finally:
                gpumem_cleanup()

        return search_max_slices_iterative(available_memory, get_mem_bytes)

    @property
    def recon_algorithm(self) -> Optional[str]:
        assert "center" in self.parameters, (
            "All recon methods should have a 'center' parameter, but it doesn't seem"
            + f" to be the case for {self.module_path}.{self.method_name}"
        )
        return self._config_params.get("algorithm", None)

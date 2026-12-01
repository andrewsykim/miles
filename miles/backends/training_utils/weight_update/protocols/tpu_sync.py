"""Weight sync over tpu-sync (Raiden): each trainer rank's FSDP shards transfer directly to rollout engines."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Iterator, Sequence

import torch
import torch.distributed as dist

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.platforms import current_platform
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.misc import get_current_node_ip

logger = logging.getLogger(__name__)

_PARALLELISM = 8
_REGISTRATION_TIMEOUT_S = 60.0
_LocalWeight = tuple[str, torch.Tensor, tuple[int, int] | None]


@contextlib.contextmanager
def _fail_on_every_rank(step: str) -> Iterator[None]:
    """Collective error barrier so no rank hangs waiting on a peer that failed."""
    local_error: Exception | None = None
    try:
        yield
    except Exception as error:
        local_error = error
    messages: list[str | None] = [None] * dist.get_world_size()
    local_message = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    dist.all_gather_object(messages, local_message, group=get_gloo_group())
    for rank, message in enumerate(messages):
        if message is not None:
            raise RuntimeError(f"{step} failed on rank {rank}: {message}") from local_error


class UpdateWeightTpuSync(WeightTransferProtocol):
    streams_buckets = False

    def __init__(self, args) -> None:
        super().__init__(args)
        self._synchronizer = None
        self._signature: list[tuple] | None = None
        self._controller_address: str | None = None
        self._controller = None
        self._controller_server = None
        self._registered_receiver_spec: tuple[dict[str, list[int]], dict[str, str]] | None = None
        self._connect_gen: int = 0
        self._engine_tp_sizes: dict[str, int] = {}
        self._engine_job_names: dict[str, str] = {}

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        assert engine_gpu_counts is not None and len(engine_gpu_counts) == len(rollout_engines)
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.group_name = "miles-tpu-sync"
        self.is_sender = True
        self._connect_gen += 1
        self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts, strict=True))
        self._engine_job_names = {
            cell_id: f"sampler{idx}_g{self._connect_gen}" for idx, cell_id in enumerate(engine_cell_ids)
        }
        self._registered_receiver_spec = None

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        raise NotImplementedError("tpu-sync moves the whole model in transfer()")

    def transfer(self, hf_weight_iterator) -> None:
        try:
            local_weights: list[_LocalWeight] = []
            with _fail_on_every_rank("[tpu-sync] prepare local weights"):
                device = current_platform.current_device() if torch.accelerator.is_available() else None
                expected_block = (dist.get_world_size(), dist.get_rank())
                seen_ptrs: set[int] = set()
                for name, tensor, block in hf_weight_iterator.iter_local_weights():
                    assert block is None or (tensor.ndim >= 2 and block == expected_block), (
                        f"[tpu-sync] {name!r} incompatible shard block={block} for shape={tuple(tensor.shape)} "
                        f"(expected {expected_block})"
                    )
                    local_weights.append((name, _own_contiguous_on_device(tensor, device, seen_ptrs), block))
            self._ensure_controller()
            with _fail_on_every_rank("[tpu-sync] bind weights"):
                if torch.accelerator.is_available():
                    torch.accelerator.synchronize()
                self._bind(local_weights)
            try:
                with _fail_on_every_rank("[tpu-sync] transfer"):
                    if dist.get_rank() == 0:
                        weight_shapes = {
                            name: [t.shape[0] * block[0], *t.shape[1:]] if block is not None else list(t.shape)
                            for name, t, block in local_weights
                        }
                        weight_dtypes = {name: str(t.dtype).removeprefix("torch.") for name, t, _ in local_weights}
                        self._push(weight_shapes, weight_dtypes)
            finally:
                if self._synchronizer is not None:
                    self._synchronizer.unbind_weights()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._shutdown_synchronizer()
        server, self._controller_server, self._controller = self._controller_server, None, None
        self._controller_address = None
        self._registered_receiver_spec = None
        if server is not None:
            try:
                server.stop()
            except Exception:
                logger.warning("[tpu-sync] RaidenControllerServer.stop() failed", exc_info=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_controller(self) -> None:
        if self._controller_address is not None:
            return
        with _fail_on_every_rank("[tpu-sync] start controller"):
            if dist.get_rank() == 0:
                from tpu_sync.rpc import raiden_controller

                controller = raiden_controller.RaidenController(port=0)
                server = raiden_controller.RaidenControllerServer(controller)
                try:
                    port = server.start()
                except Exception:
                    server.stop()
                    raise
                self._controller, self._controller_server = controller, server
                self._controller_address = f"{get_current_node_ip()}:{port}"
        address = [self._controller_address]
        dist.broadcast_object_list(address, src=0, group=get_gloo_group())
        self._controller_address = address[0]

    def _bind(self, local_weights: list[_LocalWeight]) -> None:
        signature = [(name, tuple(t.shape), t.dtype, block) for name, t, block in local_weights]
        tensors = [[t] for _, t, _ in local_weights]
        if self._synchronizer is not None:
            if signature == self._signature:
                self._synchronizer.bind_weights(tensors)
                return
            self._shutdown_synchronizer()

        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer
        from tpu_sync.rpc import raiden_controller

        bind_ip = get_current_node_ip()
        self._synchronizer = WeightSynchronizer(
            tensors,
            local_port=0,
            parallelism=_PARALLELISM,
            listener_port=0,
            bind_ip=bind_ip,
            unsafe_skip_buffer_lock=True,
            auto_h2d=False,
        )
        self._signature = signature
        raiden_controller.RaidenControllerClientFacade(self._controller_address).register_work_unit(
            raiden_controller.RaidenId(job_name="trainer", job_replica_id=str(dist.get_rank()), data_name="weights"),
            [f"{bind_ip}:{self._synchronizer.local_port}"],
            f"{bind_ip}:{self._synchronizer.listener_port}",
            mesh_shape=[max([1] + [block[0] for _, _, block in local_weights if block is not None]), 1],
            variables=[_trainer_variable(i, name, t, block) for i, (name, t, block) in enumerate(local_weights)],
            mesh_axes=["fsdp", "tp"],
        )

    def _shutdown_synchronizer(self) -> None:
        ws, self._synchronizer, self._signature = self._synchronizer, None, None
        if ws is not None:
            try:
                ws.shutdown()
            except Exception:
                logger.warning("[tpu-sync] WeightSynchronizer.shutdown() failed", exc_info=True)

    def _push(self, weight_shapes: dict[str, list[int]], weight_dtypes: dict[str, str]) -> None:
        from tpu_sync.rpc import raiden_controller

        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            return
        receiver_spec = (weight_shapes, weight_dtypes)
        if self._registered_receiver_spec != receiver_spec:
            futures = [
                u.submit_client_call(
                    "collective_rpc",
                    method="init_tpu_sync_on_worker",
                    kwargs={
                        "controller_address": self._controller_address,
                        "job_name": self._engine_job_names[u.cell_id],
                        "weight_shapes": weight_shapes,
                        "weight_dtypes": weight_dtypes,
                        "parallelism": _PARALLELISM,
                    },
                )
                for u in updaters
            ]
            async_utils.wait_futures(futures)
            self._registered_receiver_spec = receiver_spec
            updaters = [u for u in updaters if not u.is_errored]
            if not updaters:
                return

        src_units = [
            raiden_controller.RaidenId(job_name="trainer", job_replica_id=str(r), data_name="weights")
            for r in range(dist.get_world_size())
        ]
        dst_units = [
            raiden_controller.RaidenId(
                job_name=self._engine_job_names[u.cell_id], job_replica_id=str(r), data_name="weights"
            )
            for u in updaters
            for r in range(self._engine_tp_sizes[u.cell_id])
        ]
        _wait_for_registration(self._controller, src_units + dst_units)
        req_id = f"miles-{time.time_ns()}"
        transfer = self._controller.start_transfer(
            src_units=src_units,
            dst_units=dst_units,
            dst_mem_type=raiden_controller.RaidenMemoryType.DRAM,
            use_block_chunks=True,
            is_sender=True,
            expected_block_count=0,
            parallelism=_PARALLELISM,
            req_id=req_id,
        )
        timeout = self.args.update_weight_engine_request_timeout
        try:
            async_utils.run(asyncio.wait_for(transfer.wait(), timeout=timeout))
        except TimeoutError as err:
            raise TimeoutError(f"[tpu-sync] transfer {req_id!r} timed out after {timeout}s") from err
        async_utils.wait_futures(
            [u.submit_client_call("collective_rpc", method="install_tpu_sync_weights") for u in updaters]
        )


def _own_contiguous_on_device(tensor: torch.Tensor, device: torch.device | None, seen_ptrs: set[int]) -> torch.Tensor:
    """Return a detached, contiguous, storage-owning tensor with a unique data_ptr for Raiden binding."""
    needs_clone = (
        tensor._base is not None
        or tensor.storage_offset() != 0
        or tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()
    )
    tensor = tensor.detach()
    if device is not None and tensor.device != device:
        tensor, needs_clone = tensor.to(device), False
    if not tensor.is_contiguous():
        tensor, needs_clone = tensor.contiguous(), False
    if needs_clone or tensor.data_ptr() in seen_ptrs:
        tensor = tensor.clone()
    seen_ptrs.add(tensor.data_ptr())
    return tensor


def _trainer_variable(index: int, name: str, tensor: torch.Tensor, block: tuple[int, int] | None):
    from tpu_sync.rpc import raiden_service_pb2

    shape = [tensor.shape[0] * block[0], *tensor.shape[1:]] if block is not None else list(tensor.shape)
    count, shard_idx = (1, 0) if block is None else block
    return raiden_service_pb2.VariableMetadataProto(
        name=name,
        shape=shape,
        layout=list(range(len(shape) - 1, -1, -1)),
        item_size=tensor.element_size(),
        layer_idx=index,
        mesh_shape=[count] + [1] * (len(shape) - 1),
        sharding_spec=(["fsdp"] if block is not None else [""]) + [""] * (len(shape) - 1),
        global_shard_indices=[shard_idx],
    )


def _wait_for_registration(controller, units: list) -> None:
    deadline = time.perf_counter() + _REGISTRATION_TIMEOUT_S
    while True:
        missing = [u for u in units if u not in controller.get_registered_units()]
        if not missing:
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(f"[tpu-sync] units never registered with controller: {missing}")
        time.sleep(0.1)

# Copyright 2026 Marin Community
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A preemption on one DP rank must free that request's Mamba slot.

Each DP rank's Mamba slot pool holds exactly one slot per running seat. When a
rank scheduler preempts a request and admits a new one in the same step, the
worker can only seat the new request if the merged DP output tells it the old
request was preempted. Without that, the worker keeps the preempted request's
slot and runs out of slots in `InputBatch.add_request`.
"""

from unittest.mock import MagicMock, patch

from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (CachedRequestData, NewRequestData,
                                       SchedulerOutput)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig

from tpu_inference.core.sched.dp_scheduler import DPScheduler
from tpu_inference.runner.input_batch import CachedRequestState, InputBatch
from tpu_inference.runner.persistent_batch_manager import \
    PersistentBatchManager

DP_SIZE = 2
PROMPT = [1, 2, 3]


def _dp_scheduler() -> DPScheduler:
    config = MagicMock(spec=VllmConfig)
    config.sharding_config = MagicMock()
    config.sharding_config.total_dp_size = DP_SIZE
    config.scheduler_config = MagicMock()
    config.scheduler_config._original_scheduler_cls = Scheduler
    config.scheduler_config.max_num_seqs = 1
    config.scheduler_config.max_num_batched_tokens = 16
    config.scheduler_config.async_scheduling = False
    config.cache_config = MagicMock()
    config.cache_config.enable_prefix_caching = False
    kv_cache_config = MagicMock(spec=KVCacheConfig)
    kv_cache_config.num_blocks = 8

    mp_context = MagicMock()
    mp_context.Pipe = MagicMock(return_value=(MagicMock(), MagicMock()))
    with patch(
            "tpu_inference.core.sched.dp_scheduler._scheduler_worker_process"
    ), patch("multiprocessing.get_context", return_value=mp_context):
        return DPScheduler(vllm_config=config,
                           kv_cache_config=kv_cache_config,
                           structured_output_manager=MagicMock(),
                           block_size=16)


def _rank_output(*,
                 new_req_id: str | None = None,
                 preempted_req_ids: set[str] | None = None) -> SchedulerOutput:
    new_reqs = []
    num_scheduled_tokens = {}
    if new_req_id is not None:
        new_reqs.append(
            NewRequestData(req_id=new_req_id,
                           prompt_token_ids=PROMPT,
                           mm_features=[],
                           sampling_params=SamplingParams(temperature=0.0),
                           pooling_params=None,
                           block_ids=([2], ),
                           num_computed_tokens=0,
                           lora_request=None))
        num_scheduled_tokens[new_req_id] = len(PROMPT)
    return SchedulerOutput(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=preempted_req_ids,
        has_structured_output_requests=False,
        pending_structured_output_tokens=False,
    )


def test_preempt_and_admit_on_one_rank_reuses_the_freed_mamba_slot():
    # One running seat, and so one Mamba slot, per DP rank.
    input_batch = InputBatch(max_num_reqs=DP_SIZE,
                             max_model_len=16,
                             max_num_batched_tokens=16,
                             pin_memory=False,
                             vocab_size=128,
                             block_sizes=[16],
                             dp_size=DP_SIZE)
    input_batch.has_mamba_layers = True
    running = CachedRequestState(
        req_id="running",
        prompt_token_ids=PROMPT,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        pooling_params=None,
        block_ids=([1], ),
        num_computed_tokens=len(PROMPT),
        lora_request=None,
        output_token_ids=[])
    requests = {running.req_id: running}
    input_batch.add_request(running, dp_rank=0)
    slot = running.mamba_state_slot
    manager = PersistentBatchManager(requests,
                                     input_batch,
                                     encoder_cache={},
                                     uses_mrope=False,
                                     model_config=MagicMock(),
                                     is_last_rank=True)

    scheduler = _dp_scheduler()
    scheduler.assigned_dp_rank = {"running": 0, "admitted": 0}
    # Rank 0 preempts the running request and admits a new one in its seat;
    # rank 1 leaves preempted_req_ids at its default of None.
    combined = scheduler._combine_scheduler_outputs([
        _rank_output(new_req_id="admitted", preempted_req_ids={"running"}),
        _rank_output(),
    ])

    manager.update_states(combined, None)

    assert running.mamba_state_slot is None
    assert requests["admitted"].mamba_state_slot == slot
    assert input_batch.req_ids == ["admitted"]

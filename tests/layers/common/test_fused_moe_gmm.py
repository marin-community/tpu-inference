# Copyright 2025 Google LLC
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

from unittest import mock

import jax.numpy as jnp
from absl.testing import absltest, parameterized
from jax._src import tpu_info
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.gmm_v2.gmm_v2 import (Dimensions,
                                                         InputConfigs,
                                                         calculate_tiling)

from tpu_inference.layers.common.fused_moe_gmm import moe_tiling

# Snowball 67B-A2B's expert up/gate matmul at TP=8 with 512 batched tokens.
_SNOWBALL_TP8 = Dimensions(size_m=512,
                           size_k=2560,
                           size_n=512,
                           size_group=256,
                           size_lhs_group=256,
                           size_lhs_sublane=8)
_BF16 = InputConfigs(quant_dtype=None,
                     quant_block_size=None,
                     dtype=jnp.bfloat16)


def _tiles(chip, tile_fn):
    info = tpu_info.get_tpu_info_for_chip(chip, 1)
    limit = int(info.vmem_capacity_bytes * 0.9)
    with mock.patch.object(pltpu, "get_tpu_info", return_value=info):
        return tile_fn(_SNOWBALL_TP8, _BF16, _BF16, limit, "silu")


class MoeTilingTest(parameterized.TestCase):

    def test_v4_snowball_tp8_picks_a_tile_that_leaves_vmem_headroom(self):
        # tokamax alone picks tile_m=512, which compiled to 16.22 MiB of v4's 16 MiB.
        self.assertEqual(
            _tiles(tpu_info.ChipVersion.TPU_V4, calculate_tiling).tile_m, 512)
        self.assertEqual(
            _tiles(tpu_info.ChipVersion.TPU_V4, moe_tiling).tile_m, 384)

    @parameterized.parameters(tpu_info.ChipVersion.TPU_V5P,
                              tpu_info.ChipVersion.TPU_V6E)
    def test_large_vmem_chips_keep_tokamax_tiling(self, chip):
        self.assertEqual(_tiles(chip, moe_tiling),
                         _tiles(chip, calculate_tiling))


if __name__ == "__main__":
    absltest.main()

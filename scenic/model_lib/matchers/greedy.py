# Copyright 2026 The Scenic Authors.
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

"""Greedy matcher."""
import jax
import jax.numpy as jnp


@jax.vmap
def greedy_matcher(cost):
  """Computes greedy bipartite matching given a cost matrix.

  The code applies to a single matrix; vmap is applied for batching.

  Args:
    cost: jnp.ndarray; Cost matrix for the matching of shape [N, M].

  Returns:
    An assignment of size [2, min(N, M)].
  """
  # Ensure that the shorter dimension comes first:
  transposed = cost.shape[0] > cost.shape[1]
  if transposed:
    cost = jnp.transpose(cost)

  # Track row and column availability explicitly. Masking selected rows
  # and columns with max_cost + 1 does not work across the cost range: for
  # large finite float costs max_cost + 1 rounds back to max_cost, and for
  # maximal integer costs it overflows, so the same row and column could
  # be selected again.
  max_cost = jnp.max(cost)

  def select(available, _):
    rows_available, cols_available = available
    pairs_available = rows_available[:, None] & cols_available[None, :]
    # The minimum over available pairs. Unavailable pairs are replaced by
    # max_cost only for this reduction; the selection below then picks the
    # first available pair attaining the minimum, in row-major order, so
    # no representable sentinel larger than every cost is needed.
    min_cost = jnp.min(jnp.where(pairs_available, cost, max_cost))
    candidates = pairs_available & (cost == min_cost)
    min_index_flat = jnp.argmax(candidates)
    min_row, min_col = jnp.unravel_index(min_index_flat, cost.shape)
    rows_available = rows_available.at[min_row].set(False)
    cols_available = cols_available.at[min_col].set(False)
    return (rows_available, cols_available), jnp.array([min_row, min_col])

  init_available = (jnp.ones(cost.shape[0], dtype=bool),
                    jnp.ones(cost.shape[1], dtype=bool))
  _, indices = jax.lax.scan(
      f=select, init=init_available, xs=None, length=cost.shape[0])

  if transposed:
    indices = jnp.flip(indices, axis=1)

  # From [N/M, 2] to [2, N/M]:
  return jnp.transpose(indices)

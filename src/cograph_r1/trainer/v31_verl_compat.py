"""Compatibility shims for the V3.1 verl/vLLM training path.

These shims are intentionally narrow.  They do not change the V3.1 reward,
agent loop, or checkpoint weight-sync logic.  They only smooth over a vLLM
0.9.1 API mismatch in verl 0.9.0.dev: verl calls
``AsyncLLM.wait_for_requests_to_drain()``, but that method is not present in
the installed vLLM engine.
"""

from __future__ import annotations

import asyncio
from typing import Any

import ray
from verl.checkpoint_engine import CheckpointEngineManager
from verl.utils.ray_utils import auto_await


class CoGraphV31CheckpointEngineManager(CheckpointEngineManager):
    """Checkpoint manager with vLLM 0.9.1-safe rollout drain handling.

    The upstream manager delegates ``sleep_replicas`` and
    ``release_kv_cache_replicas`` to each rollout replica.  The installed verl
    replica implementation first calls ``wait_for_requests_to_drain`` on the
    vLLM engine.  That method is absent in vLLM 0.9.1, so the trainer fails
    before the first rollout/update smoke can run.

    At the trainer call sites where these methods are used, requests have
    either not started yet or ``generate_sequences`` has already returned.  This
    shim therefore replaces the missing drain with a fail-loud no-inflight
    check: if any server still has requests, it raises instead of silently
    sleeping through an active generation.  Weight synchronization, abort/resume,
    and process-group handling remain the upstream implementation.
    """

    @auto_await
    async def sleep_replicas(self):
        await asyncio.gather(*(self._sleep_replica_with_no_inflight_guard(replica) for replica in self.replicas))

    @auto_await
    async def release_kv_cache_replicas(self):
        await asyncio.gather(*(self._release_replica_kv_with_no_inflight_guard(replica) for replica in self.replicas))

    async def _sleep_replica_with_no_inflight_guard(self, replica):
        servers = getattr(replica, "servers", None)
        if not servers:
            await replica.sleep()
            return
        await self._assert_no_inflight_requests(servers)
        await asyncio.gather(*(server.sleep.remote() for server in servers))

    async def _release_replica_kv_with_no_inflight_guard(self, replica):
        servers = getattr(replica, "servers", None)
        if not servers:
            await replica.release_kv_cache()
            return
        await self._assert_no_inflight_requests(servers)
        await asyncio.gather(*(server.release_kv_cache.remote() for server in servers))

    async def _assert_no_inflight_requests(self, servers) -> None:
        # vLLM 0.9.1 exposes abort_all_requests on the verl server actor but
        # not wait_for_requests_to_drain on AsyncLLM.  Calling abort with
        # reset_prefix_cache=False is a conservative probe: in the expected
        # trainer states it returns aborted_count=0.  If it aborts anything, the
        # trainer state is not safe to sleep/sync, so fail loudly.
        futures = [server.abort_all_requests.remote(False) for server in servers]
        results: list[dict[str, Any]] = await asyncio.gather(*(self._await_ref(ref) for ref in futures))
        bad = [result for result in results if result.get("aborted_count", 0) or result.get("error")]
        if bad:
            raise RuntimeError(
                "Unsafe vLLM sleep/release: in-flight requests were present before "
                f"checkpoint sync boundary: {bad}"
            )

    async def _await_ref(self, ref):
        return await asyncio.to_thread(ray.get, ref)

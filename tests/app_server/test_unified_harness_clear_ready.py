"""Regression test: ``session/ready/wait`` on a cleared session must not hang.

``/clear`` replaces the session, and the client then waits for the new one to
be ready before it accepts input. The new session's ``after_response`` (which
announces it) runs only once the server has sent the clear response, so
ready/wait must not depend on it.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from tests.app_server.test_unified_harness_backend_adapter import (
    _test_session_runtime_builder,
)
from tests.conftest import build_test_vibe_config
from vibe.app_server._listed_rows import ListedRows
from vibe.app_server._session_hosts import NO_SESSION_HOSTS
from vibe.app_server._session_lease_poll import SharedSessionLeases
from vibe.app_server.protocol import SessionHistoryClearParams, SessionStartParams


@pytest.mark.asyncio
async def test_ready_wait_after_clear_completes_before_after_response() -> None:
    vibe_runtime = pytest.importorskip("mistralai_vibe_local_harness.vibe")
    from vibe.app_server._unified_harness_backend_adapter import adapt_harness_host

    host = adapt_harness_host(
        vibe_runtime.create_harness_host(),
        _test_session_runtime_builder(build_test_vibe_config()),
        session_hosts=NO_SESSION_HOSTS,
        session_leases=SharedSessionLeases(),
        listed_rows=ListedRows(),
    )
    started = await host.start(SessionStartParams())
    try:
        cleared = await host.clear_history(
            started.backend,
            SessionHistoryClearParams(session_id=started.backend.session_id),
        )
        backend = cast(Any, cleared.backend)
        assert backend.session_id != started.backend.session_id

        # Deliberately not calling ``cleared.after_response``.
        result = await asyncio.wait_for(
            backend.dispatch_extension("session/ready/wait", {}), timeout=10.0
        )

        assert result.response.ready is True
    finally:
        await host.shutdown()

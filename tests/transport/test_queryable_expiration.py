# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Exercise query expiry with real queues and waiting threads, without a Zenoh session."""

import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.transport.zenoh import BoundedQueryable


def _query(key):
    return SimpleNamespace(key_expr=key, payload=None, reply=Mock(), drop=Mock())


@pytest.mark.parametrize("timeout", [None, 2.0])
@pytest.mark.parametrize("capacity", [1, 2])
def test_waiting_get_reclaims_expired_inflight_capacity(monkeypatch, timeout, capacity):
    channel = BoundedQueryable(capacity=capacity, maximum=64, reply_timeout=0.05)
    first_query = _query("first")
    channel._receive(first_query)
    first = channel.get()
    if capacity == 2:
        unexpired_query = _query("unexpired")
        channel._receive(unexpired_query)
        unexpired = channel.get()
        unexpired.deadline = time.monotonic() + 30
    entered = Event()
    released = Event()
    original_get = channel._queue.get
    original_release = channel._release

    def observe_get(*args, **kwargs):
        entered.set()
        return original_get(*args, **kwargs)

    def observe_release(pending):
        original_release(pending)
        if pending is first:
            released.set()

    monkeypatch.setattr(channel._queue, "get", observe_get)
    monkeypatch.setattr(channel, "_release", observe_release)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(channel.get, timeout)
            started = entered.wait(1)
            reclaimed_while_waiting = released.wait(0.5)
            if not reclaimed_while_waiting:
                # Release explicitly on the unfixed implementation so get(None) also exits.
                first.drop()
            next_query = _query("next")
            channel._receive(next_query)
            next_pending = future.result(2)
            assert started
            assert reclaimed_while_waiting
            assert next_pending.key == "next"
            assert channel.dropped == 0
            first_query.drop.assert_called_once()
            if capacity == 2:
                unexpired_query.drop.assert_not_called()
            next_pending.drop()
    finally:
        channel.close()


def test_expiry_wakeup_keeps_the_original_get_timeout():
    channel = BoundedQueryable(capacity=1, maximum=64, reply_timeout=0.03)
    query = _query("first")
    channel._receive(query)
    channel.get()
    try:
        start = time.monotonic()
        with pytest.raises(Empty):
            channel.get(timeout=0.2)
        assert time.monotonic() - start >= 0.15
        query.drop.assert_called_once()
        assert not channel._pending
    finally:
        channel.close()


def test_poll_reclaims_expired_query_without_waiting():
    channel = BoundedQueryable(capacity=1, maximum=64, reply_timeout=30)
    query = _query("first")
    channel._receive(query)
    pending = channel.get()
    pending.deadline = time.monotonic() - 1
    try:
        with pytest.raises(Empty):
            channel.get(timeout=0)
        query.drop.assert_called_once()
        channel._receive(_query("next"))
        assert channel.get(timeout=0).key == "next"
        assert channel.dropped == 0
    finally:
        channel.close()

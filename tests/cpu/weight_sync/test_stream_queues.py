#!/usr/bin/env python
"""The hardware work queue count a process runs under is reported, never set: the packed push's streams overlap only
above one queue and the images bake one, so a sync's log says which regime it ran in."""

from __future__ import annotations

import logging

import pytest

from halo.env import cuda_device_max_connections
from halo.weight_sync.clients import base as client_base
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from tests.common.weight_sync import offline_client
from tests.common.weight_sync_ring import FakeRing, fake_servers, ring_client_class

_LEVER = "CUDA_DEVICE_MAX_CONNECTIONS"


@pytest.mark.parametrize(("raw", "queues"), [(None, None), ("", None), ("  ", None), ("1", 1), ("8", 8)])
def test_the_queue_count_is_read_as_the_driver_took_it(monkeypatch, raw, queues):
    if raw is None:
        monkeypatch.delenv(_LEVER, raising=False)
    else:
        monkeypatch.setenv(_LEVER, raw)

    assert cuda_device_max_connections() == queues


def test_a_value_the_driver_would_refuse_reads_as_unset(monkeypatch):
    """The driver takes an integer, so anything else is reported as unset rather than as a queue count."""
    monkeypatch.setenv(_LEVER, "eight")

    assert cuda_device_max_connections() is None


def test_one_queue_is_reported_as_serializing_the_pushs_streams(monkeypatch, caplog):
    monkeypatch.setenv(_LEVER, "1")
    client = offline_client(VLLMWeightSyncClient)

    with caplog.at_level(logging.INFO, logger=client_base.__name__):
        client.announce_stream_queues()

    [reported] = [record.getMessage() for record in caplog.records if _LEVER in record.getMessage()]
    assert "one hardware work queue" in reported and "4-8" in reported, reported


@pytest.mark.parametrize("queues", ["4", "8"])
def test_more_than_one_queue_is_the_overlapping_regime_and_says_nothing(monkeypatch, caplog, queues):
    monkeypatch.setenv(_LEVER, queues)
    client = offline_client(VLLMWeightSyncClient)

    with caplog.at_level(logging.INFO, logger=client_base.__name__):
        client.announce_stream_queues()

    assert not [record for record in caplog.records if _LEVER in record.getMessage()]


def test_unset_names_the_driver_default_instead_of_a_number(monkeypatch, caplog):
    monkeypatch.delenv(_LEVER, raising=False)
    client = offline_client(VLLMWeightSyncClient)

    with caplog.at_level(logging.INFO, logger=client_base.__name__):
        client.announce_stream_queues()

    [reported] = [record.getMessage() for record in caplog.records if _LEVER in record.getMessage()]
    assert "unset (the driver default of 8)" in reported, reported


def test_forming_the_group_reports_the_queues_once(monkeypatch, caplog):
    """One line per communicator: a push's log then says whether its streams could overlap."""
    monkeypatch.setenv(_LEVER, "1")
    servers = fake_servers("vllm", [1])
    pool = WeightSyncPool(
        server_configs=[{"url": servers[0].url}],
        connection_timeout=5.0,
        client_cls=ring_client_class("vllm", FakeRing()),
        base_group_port=0,
        topology="per_server",
    )
    try:
        with caplog.at_level(logging.INFO, logger=client_base.__name__):
            pool.init_communicator("cpu")
        reported = [record.getMessage() for record in caplog.records if _LEVER in record.getMessage()]
    finally:
        pool.close_communicator()
        servers[0].close()

    assert len(reported) == 1, reported


def test_a_transport_formed_without_a_queue_count_reports_too(monkeypatch, caplog):
    """An image without the `ENV` line leaves the driver's own default, which still has to be named."""
    monkeypatch.delenv(_LEVER, raising=False)
    servers = fake_servers("sglang", [1])
    pool = WeightSyncPool(
        server_configs=[{"url": servers[0].url}],
        connection_timeout=5.0,
        client_cls=ring_client_class("sglang", FakeRing()),
        base_group_port=0,
        topology="per_server",
    )
    try:
        with caplog.at_level(logging.INFO, logger=client_base.__name__):
            pool.init_communicator("cpu")
        reported = [record.getMessage() for record in caplog.records if _LEVER in record.getMessage()]
    finally:
        pool.close_communicator()
        servers[0].close()

    assert len(reported) == 1 and "unset" in reported[0], reported


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Use the real MCP client/stdio transport, real SQLite and disposable Wasmtime jobs."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip('mcp', reason='requires the service extra')
pytest.importorskip('wasmtime', reason='requires the service extra')
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from kgverify import service
from kgverify.service_protocol import baseline
from kgverify.service_store import Store


def test_stdio_authorization_isolation_verdict_timing_replay_and_dashboard(tmp_path):
    asyncio.run(_exercise(tmp_path))


async def _exercise(tmp_path):
    path = tmp_path / 'jobs.db'
    store = Store(path)
    receipts = []
    submitted = []
    for contract, blob in [
        ('wasm-relu-fp32-v1', baseline('wasm-relu-fp32-v1')),
        ('wasm-add-fp32-v1', baseline('wasm-add-fp32-v1')),
        ('wasm-add-fp32-v1', baseline('wasm-relu-fp32-v1')),
        ('wasm-relu-fp32-v1', b'not executable module bytes'),
        ('cuda-vm-relu-fp32-v1', baseline('cuda-vm-relu-fp32-v1')),
    ]:
        submitted.append({'contract': contract, 'artifact_sha256': store.authorize('alice', contract, blob),
                          'request_id': 'example-' + str(len(submitted))})

    def endpoint(principal):
        return StdioServerParameters(command=sys.executable, args=[
            '-m', 'kgverify.service', '--db', str(path), 'serve', '--principal', principal])

    def cli(*args):
        return subprocess.check_output([sys.executable, '-m', 'kgverify.service', '--db', str(path), *args],
                                       text=True, timeout=30)

    assert json.loads(cli('authorize', 'alice', submitted[0]['contract'], '--baseline')) == {
        k: submitted[0][k] for k in ('contract', 'artifact_sha256')}

    async with stdio_client(endpoint('alice')) as streams, ClientSession(*streams) as session:
        await session.initialize()
        names = {t.name for t in (await session.list_tools()).tools}
        assert names == {'submit_kernel', 'get_verification_status', 'retrieve_correctness_report',
                         'retrieve_performance_report', 'get_hardware_information', 'compare_candidate_to_baseline'}
        async def tool(name, args):
            res = await session.call_tool(name, args)
            assert not res.isError, res.content
            return res.structuredContent

        hw = await tool('get_hardware_information', {})
        assert hw['wasm']['available'] and not hw['cuda-vm']['available']
        assert (await session.call_tool('submit_kernel', {**submitted[0], 'seed': 7})).isError
        assert (await session.call_tool('submit_kernel', submitted[-1])).isError
        assert (await session.call_tool('submit_kernel', {**submitted[0], 'artifact_sha256': '0'*64})).isError
        jobs = [await tool('submit_kernel', payload) for payload in submitted[:-1]]
        assert jobs[0] == await tool('submit_kernel', submitted[0])
        first = {'job_id': jobs[0]['job_id']}
        assert (await session.call_tool('retrieve_correctness_report', first)).isError
        assert (await tool('get_verification_status', first))['state'] == 'queued'
        for item, decision in zip(jobs, ('passed_protocol:wasm-relu-fp32-v1', 'passed_protocol:wasm-add-fp32-v1',
                                         'failed_contract', 'not_verified'), strict=True):
            assert service.work(store, {}, True)['processed'] == 1
            key = {'job_id': item['job_id']}
            status = await tool('get_verification_status', key)
            correctness = await tool('retrieve_correctness_report', key)
            perf = await tool('retrieve_performance_report', key)
            comp = await tool('compare_candidate_to_baseline', key)
            assert correctness['decision'] == decision
            assert status['state'] == ('error' if decision == 'not_verified' else 'completed')
            assert perf['available'] == comp['available'] == decision.startswith('passed_protocol:')
            assert set(correctness).isdisjoint({'seed', 'trace', 'probes', 'inputs'})
            if perf['available']:
                assert comp['baseline_over_candidate_roundtrip'] == perf['baseline_median_ns'] / perf['candidate_median_ns']
                assert comp['kernel_speedup'] is None
            elif decision == 'failed_contract':
                assert correctness['finding_kinds'] == ['value_mismatch']
            receipts.append({'artifact_sha256': submitted[len(receipts)]['artifact_sha256'],
                             'status': status, 'correctness': correctness, 'performance': perf})
        replay_id = json.loads(cli('replay', first['job_id']))['job_id']
        assert json.loads(cli('worker', '--once')) == {'recovered': 0, 'processed': 1}
        old, new = (store.replay(j) for j in (first['job_id'], replay_id))
        assert new['source_job_id'] == old['job_id'] and new['seed'] == old['seed']
        assert new['trace']['environment'] == old['trace']['environment']
        def hashes(r):
            return [(p['probe'], [s.get('backing_sha256_after') for s in p['steps']]) for p in r['trace']['probes']]
        assert hashes(old) == hashes(new) and len(hashes(old)) == 6
        assert [e['state'] for e in new['events']] == ['queued', 'running', 'completed']
    async with stdio_client(endpoint('bob')) as streams, ClientSession(*streams) as session:
        await session.initialize()
        assert (await session.call_tool('submit_kernel', submitted[0])).isError
        denied = await session.call_tool('retrieve_correctness_report', first)
        missing = await session.call_tool('retrieve_correctness_report', {'job_id': '0'*32})
        assert denied.isError and denied.content == missing.content
    panel = cli('dashboard')
    print(panel)
    assert 'completed=4' in panel and 'error=1' in panel
    if report := os.environ.get('KG_PHASE6_SMOKE_EXPORT'):
        # Opt-in research receipt. No artifact bytes, seeds or private probe material.
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps({'hardware': hw, 'jobs': receipts, 'dashboard': store.dashboard(),
                                            'replay_output_hashes_matched': True,
                                            'environment': old['trace']['environment']}, indent=2) + '\n', encoding='utf-8')

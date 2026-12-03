"""MCP stdio control plane. The authenticated launcher, never JSON, sets the principal."""
from __future__ import annotations

import re
import sys

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool

from .service import hardware
from .service_protocol import CONTRACTS


def _tool(name, description, fields):
    return Tool(name=name, description=description, inputSchema={
        'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False})


_JOB = {'type': 'string', 'pattern': '^[0-9a-f]{32}$', 'maxLength': 32}
_TOOLS = (
    _tool('submit_kernel', 'Queue an operator-authorized artifact; reuse request_id on retry.', {
        'artifact_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'maxLength': 64},
        'contract': {'type': 'string', 'enum': list(CONTRACTS)},
        'request_id': {'type': 'string', 'pattern': '^[a-zA-Z0-9_.:-]{1,80}$', 'maxLength': 80}}),
    _tool('get_verification_status', 'Read your job state without revealing active holdouts.', {'job_id': _JOB}),
    _tool('retrieve_correctness_report', 'Read the final contract-scoped decision.', {'job_id': _JOB}),
    _tool('retrieve_performance_report', 'Read checked invocation costs or the reason timing was withheld.', {'job_id': _JOB}),
    _tool('get_hardware_information', 'List supported contracts and isolation backend availability.', {}),
    _tool('compare_candidate_to_baseline', 'Compare only the server-matched same-job control.', {'job_id': _JOB}),
)


def create_server(store, principal, config):
    if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', principal):
        raise ValueError('invalid configured principal')
    server = Server('kgverify-isolated', version='1')

    @server.list_tools()
    async def tools():
        return list(_TOOLS)

    @server.call_tool()
    async def call(name, arguments):
        # No client-supplied path, backend configuration, job owner or criteria.
        if name == 'submit_kernel':
            contract = arguments['contract']
            backend = CONTRACTS[contract][0]
            available = hardware(backend, config)['available']
            return store.submit(principal, contract, arguments['artifact_sha256'],
                                arguments['request_id'], available=available)
        if name == 'get_hardware_information':
            placements = {}
            for backend in ('wasm', 'cuda-vm'):
                info = hardware(backend, config)
                # Do not publish private host paths, PCI addresses or image configuration.
                placements[backend] = {k: v for k, v in info.items() if k in
                                       ('available', 'reason', 'device', 'architecture', 'processor', 'engine')}
                placements[backend]['contracts'] = [c for c, (b, _) in CONTRACTS.items() if b == backend]
            return placements
        job_id = arguments['job_id']
        if name == 'get_verification_status':
            return store.status(principal, job_id)
        if name == 'retrieve_correctness_report':
            return store.report(principal, job_id, 'correctness')
        if name in ('retrieve_performance_report', 'compare_candidate_to_baseline'):
            report = store.report(principal, job_id, 'performance')
            if name == 'compare_candidate_to_baseline' and report['available']:
                return {'available': True, 'metric': report['metric'], 'contract': report['contract'],
                        'dtype': report['dtype'], 'baseline_sha256': report['baseline_sha256'],
                        'baseline_over_candidate_roundtrip': report['baseline_median_ns'] / report['candidate_median_ns'],
                        'kernel_speedup': None}
            return report
        raise ValueError('unknown tool')

    return server


async def _limited_lines():
    # SDK normally reads to an unbounded newline. Our tools only take short IDs.
    while True:
        line = await anyio.to_thread.run_sync(sys.stdin.buffer.readline, 16_385)
        if not line or len(line) > 16_384 or not line.endswith(b'\n'):
            return
        yield line.decode('utf-8')


async def run(store, principal, config):
    server = create_server(store, principal, config)
    async with stdio_server(stdin=_limited_lines()) as (src, dst):
        await server.run(src, dst, server.create_initialization_options())

"""Reproduce the Phase 5 external-kernel study. Only two independently reviewed IDs are admitted."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import torch

from . import ood_cases as cases
from .engine import _digest, _metadata
from .gpu_backend import describe
from .gpu_campaign import _now, _save
from .ood_cuda import ARCHIVE_FOR_OP, admission, compiled, device_views
from .ood_report import export_csv, summarize

SEEDS = (4181,9049)
PROTOCOL = 'phase5-reviewed-device-ood-v1'


@torch.inference_mode()
def trial(op: str, case: str, seed: int, launch, *, repack: bool = False) -> dict:
    plan = next(r for r in cases.plan_rows() if r['op']==op and r['case']==case)
    domain = plan['scope']
    evidence = []
    if not plan['supported']:
        return {'status':'unsupported','domain':domain,'reason':domain,'steps':evidence}
    bases = None
    status = 'pass'
    for step in cases.steps(op,case,seed):
        xs = tuple(x.contiguous() for x in step.xs) if repack else step.xs
        reason = admission(op,xs)
        if reason is not None:
            return {'status':'unsupported','domain':domain,'reason':reason,'steps':evidence}
        reuse = bases is not None
        bases, gx = device_views(xs,bases)
        pre = [_digest(x.cpu()) for x in bases]
        # Independent control with the same actual CUDA view metadata and logical values.
        control = torch.relu(gx[0]) if op=='relu' else torch.mm(*gx)
        control_result = cases.comparison(step,control.cpu())
        result = launch(gx)
        observed = result.cpu()
        comparison = cases.comparison(step,observed)
        post = [_digest(x.cpu()) for x in bases]
        changed = [i for i,(before,after) in enumerate(zip(pre,post,strict=True)) if before!=after]
        evidence.append({'inputs':[_metadata(x) for x in gx],'storage_sha256':pre,'after_sha256':post,
                         'storage_reused':reuse,'changed_inputs':changed,'output':_metadata(result),
                         'output_sha256':_digest(observed),'oracle':comparison,'pytorch_control':control_result})
        if not control_result['passed']:
            status = 'control_disagreement'
        elif status!='control_disagreement' and (not comparison['passed'] or changed):
            status = 'mismatch'
    if not evidence:
        raise ValueError('an empty case cannot verify an implementation')
    return {'status':status,'domain':domain,'steps':evidence}


def run_case(op: str, case: str, seed: int, launch) -> dict:
    receipt = trial(op,case,seed,launch)
    if receipt['status']=='mismatch':
        repeated = trial(op,case,seed,launch)
        # Hashes, controls, counts and first-witness values must all replay; no clocks in steps.
        same = repeated == receipt
        receipt.update(status='reproduced_mismatch' if same else 'inconclusive',
                       confirmation={'matched':same, 'repeat':repeated})
        if case=='layout':
            receipt['paired_contiguous'] = trial(op,case,seed,launch,repack=True)
    return receipt


def _environment() -> dict:
    from cuda.bindings import nvrtc, driver
    desc = describe()
    if not desc['gpu'] or torch.cuda.device_count()!=1:
        raise RuntimeError('One visible NVIDIA CUDA device required; no synthetic or CPU kernel fallback')
    # This study uses the CUDA driver/NVRTC, not Phase 2's Triton availability flag.
    return {k:desc[k] for k in ('gpu','os','cpu','python','torch','cuda_runtime','cpu_threads','deterministic_algorithms')} | {
        'cuda_bindings':version('cuda-bindings'),'driver_api':int(driver.cuDriverGetVersion()[1]),
        'nvrtc_version':list(nvrtc.nvrtcVersion()[1:]),'float32_matmul_precision':torch.get_float32_matmul_precision()}


def collect(folder: Path, limit_s: float) -> dict:
    if not math.isfinite(limit_s) or not 0 < limit_s <= 86400:
        raise ValueError('budget must be finite and in (0,86400] seconds')
    root = Path(__file__).parent
    sources = ('ood_archive','ood_cases','ood_cuda','ood_report','ood_study','engine','gpu_campaign','gpu_backend')
    conf = {'protocol':PROTOCOL,'environment':_environment(),'seeds':list(SEEDS),
            'cases':{op:list(menu) for op,menu in cases.CASES.items()},
            'plan':cases.plan_rows(),'approved_ids':ARCHIVE_FOR_OP,
            'sha256':{k:hashlib.sha256((root/(k+'.py')).read_bytes()).hexdigest() for k in sources}}
    folder.mkdir(parents=True,exist_ok=True)
    path = folder / 'ledger.json'
    ledger = json.loads(path.read_text(encoding='utf8')) if path.exists() else {
        'manifest':conf,'created_utc':_now(),'budgets':[],'attempts':[]}
    if ledger['manifest']!=conf:
        raise ValueError('source, case or environment changed; preserve this ledger and choose a new directory')
    for a in ledger['attempts']:
        if a['state']=='running':
            a.update(state='lost',charge_basis='estimated_remaining_reservation')
    cap = int(limit_s*1e9)
    if not ledger['budgets'] or ledger['budgets'][-1]['limit_ns']!=cap:
        ledger['budgets'].append({'utc':_now(),'limit_ns':cap})
    _save(path,ledger)
    total = sum(a['charged_ns'] for a in ledger['attempts'])
    done = {tuple(a['key']) for a in ledger['attempts'] if a['state'] in ('completed','error')}

    def attempt(key,fn):
        nonlocal total
        rec = {'key':list(key),'state':'running','started_utc':_now(),'charged_ns':cap-total,
               'charge_basis':'reservation','observed_ns':None}
        ledger['attempts'].append(rec)
        _save(path,ledger)
        start = perf_counter_ns()
        try:
            rec['receipt'] = fn()
            rec['state'] = 'completed'
        except Exception as exc:
            rec.update(state='error',detail=str(exc),error_type=type(exc).__name__)
        except BaseException:
            rec['state'] = 'interrupted'
            raise
        finally:
            ns = perf_counter_ns()-start
            rec.update(charged_ns=ns,observed_ns=ns,charge_basis='observed_action_wall',ended_utc=_now())
            total += ns
            _save(path,ledger)
        return rec['state']=='completed'

    for op,menu in cases.CASES.items():
        pending = [(op,c,s) for s in SEEDS for c in menu if (op,c,s) not in done]
        if not pending or total>=cap:
            continue
        with ExitStack() as stack:
            kernel = None
            def build():
                nonlocal kernel
                metadata,kernel = stack.enter_context(compiled(op))
                return metadata
            if not attempt((op,'build',None),build):
                continue
            for key in pending:
                if total>=cap:
                    break
                attempt(key,lambda:run_case(*key,kernel))
    summary = summarize(ledger)
    _save(folder/'summary.json',summary)
    export_csv(folder/'policy_replay.csv',summary)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/phase5'))
    p.add_argument('--budget-s',type=float,default=90.)
    p.add_argument('--report-only',action='store_true',help='rebuild reports from JSON without network, compiler or GPU')
    args = p.parse_args()
    if args.report_only:
        summary = summarize(json.loads((args.out/'ledger.json').read_text(encoding='utf8')))
        _save(args.out/'summary.json',summary)
        export_csv(args.out/'policy_replay.csv',summary)
    else:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        summary = collect(args.out,args.budget_s)
    print(json.dumps({k:v for k,v in summary.items() if k!='policy_replay'},indent=2))
    return 0 if summary['complete'] else 1


if __name__=='__main__':
    raise SystemExit(main())

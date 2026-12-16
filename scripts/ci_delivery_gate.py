"""Verify committed CT01 evidence; package an experimental source-only delivery.

This is NOT a GPU test, registry pull, cryptographic attestation, or production gate.
Only known, UTF-8 tracked text files may be rewritten to the qualified LF/CRLF bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone

METRICS = 'reports/metrics/'
CT = METRICS + 'CT01_docker_cuda_containerization_report.json'
SV02 = METRICS + 'SV02_fixed_batch_serving_report.json'
SV01 = METRICS + 'SV01_fastapi_serving_report.json'
PK = METRICS + 'PK01_cuda_model_packaging_report.json'
MAN = METRICS + 'PK01_cuda_bundle_manifest.json'
IR = METRICS + 'IR01_inference_readiness_report.json'
BUILD_NOTEBOOK = 'notebooks/20_docker_cuda_containerization.ipynb'
CONTEXT_TO_TRACKED = {
    'Dockerfile': 'docker/Dockerfile.cuda',
    '.dockerignore': 'docker/dockerignore.cuda',
    'bootstrap_registry.py': 'docker/bootstrap_registry.py',
    'requirements.cuda.txt': 'docker/requirements.cuda.txt',
    **{p:p for p in (
        'src/assetiq/__init__.py', 'src/assetiq/api.py', 'src/assetiq/streaming.py',
        'src/assetiq/fixed_batch.py', 'src/assetiq/assetiq_cuda_window_scorer.py',
        'src/assetiq/mlflow_cuda_entrypoint.py', 'tests/test_fixed_batch.py',
        'tests/test_serving_api.py', PK, MAN, SV02)},
}
REPORT_LINKS = {
    'source_sv02_report_sha256':SV02, 'source_sv01_report_sha256':SV01,
    'source_packaging_report_sha256':PK, 'source_bundle_manifest_sha256':MAN,
    'source_readiness_report_sha256':IR,
}
AUDIT_FIELDS = {'timestamp','segment_id','ready','buffered_readings','reset_reason','status',
                'threshold_exceeded','alert_active','alert_episode_started','simulated_notification',
                'real_notification_sent','scored_coverage','score'}
SEGMENTS = ['train_1','train_2','validation_85','validation_86','validation_87','validation_88']
EXPECTED_RUNTIME = {'python':'3.14.11','torch':'2.11.0+cu128','cuda_build':'12.8'}


class GateError(RuntimeError):
    """Qualification evidence is absent, stale, invalid, or inconsistent."""


def require(condition, message):
    if not condition:
        raise GateError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_local(root, relative):
    path = Path(root) / relative
    require(path.is_file() and path.resolve().is_relative_to(Path(root).resolve()),
            f'Missing or unsafe path: {relative}')
    return path.read_bytes()


def qualified_text(raw, expected, label):
    """Return precisely the bytes recorded by CT01, not a new hash standard."""
    require(type(expected) is str and re.fullmatch(r'[0-9a-f]{64}', expected), f'Invalid SHA-256: {label}')
    if digest(raw) == expected:
        return raw
    try:
        raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise GateError(f'Not qualified UTF-8 text: {label}') from exc
    lf = raw.replace(b'\r\n', b'\n')
    require(b'\r' not in lf, f'Unexpected bare carriage return: {label}')
    for candidate in (lf, lf.replace(b'\n', b'\r\n')):
        if digest(candidate) == expected:
            return candidate
    raise GateError(f'Qualification hash mismatch: {label}. Re-qualify changed serving sources; do not edit old evidence.')


def exact_int(value, expected):
    return type(value) is int and value == expected


def validate_audit(audit, observations, scored, label):
    require(exact_int(audit.get('observations'), observations), f'{label}: observation coverage')
    require(exact_int(audit.get('expected_scored'), scored), f'{label}: expected score coverage')
    require(exact_int(audit.get('actual_scored'), scored), f'{label}: actual score coverage')
    require(audit.get('all_checks_passed') is True, f'{label}: unsuccessful audit')
    require(audit.get('failed_source_record_ids') == [], f'{label}: failed records')
    counts = audit.get('mismatch_counts', {})
    require(set(counts) == AUDIT_FIELDS, f'{label}: audit fields omitted or changed')
    require(all(exact_int(v, 0) for v in counts.values()), f'{label}: nonzero mismatch')
    error = audit.get('maximum_absolute_score_difference')
    require(type(error) in (int,float) and math.isfinite(error) and error >= 0,
            f'{label}: invalid score difference')
    # The original CT01 tolerance/row-level check is the pass rule, not a new max-error threshold.
    return error


def validate_notebook(root):
    raw = read_local(root, BUILD_NOTEBOOK)
    try:
        n = json.loads(raw)
        require(n.get('nbformat') == 4 and isinstance(n.get('cells'), list) and n['cells'],
                'Notebook is missing cells')
        require(any(c.get('cell_type') == 'code' for c in n['cells']), 'Notebook contains no code')
        # Preserve executable source, discard outputs, execution state, and cell metadata.
        cells = []
        for i, c in enumerate(n['cells']):
            kind = c.get('cell_type')
            require(kind in ('code','markdown','raw'), f'Unexpected notebook cell type {kind}')
            source = c.get('source', '')
            if isinstance(source, list): source = ''.join(source)
            require(isinstance(source,str), 'Invalid notebook source')
            cell = {'cell_type':kind,'id':f'ct01-{i:03d}','metadata':{},'source':source}
            if kind == 'code':
                compile(source, f'{BUILD_NOTEBOOK}:{i}', 'exec')
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)
        return (json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{
                  'name':'python3','language':'python','display_name':'Python 3'}},'cells':cells},
                  indent=2,ensure_ascii=False)+'\n').encode()
    except (ValueError, SyntaxError, TypeError, GateError) as exc:
        raise GateError(f'Restore and commit a valid {BUILD_NOTEBOOK} before delivery: {exc}') from exc


def verify_evidence(root):
    """Verify the allowlisted, reproducible parts of CT01 using no GPU or data."""
    root = Path(root)
    raw_ct = read_local(root, CT)
    c = json.loads(raw_ct)
    for key, value in {'project':'AssetIQ','report_id':'CT01','candidate':'C01','policy':'P03',
                       'readiness_mode':'R01','registry_uri':'models:/AssetIQ_C01_CUDA_Experimental/1',
                       'inference_device':'cuda','deployment_status':'experimental_offline_only'}.items():
        require(c.get(key) == value, f'Unexpected CT01 field: {key}')
    for key in ('container_demo_qualified','no_gpu_rejection_passed','test_input_rejected','same_sv02_replay_population'):
        require(c.get(key) is True, f'CT01 did not pass {key}')
    for key in ('production_approved','production_model_selected','cpu_fallback','test_partition_accessed',
                'checkpoint_retrained','scaler_refitted','threshold_changed','policy_changed',
                'actual_notifications_sent','live_service_deployed'):
        require(c.get(key) is False, f'Unsatisfied restriction: {key}')
    require(exact_int(c.get('execution_batch_size'),512), 'Wrong CUDA execution shape')
    require(exact_int(c.get('synthetic_api_tests_passed'),14), 'Missing original CT01 synthetic tests')
    require(c.get('absolute_score_tolerance') == 1e-6 and c.get('relative_score_tolerance') == 2e-5,
            'Frozen numerical tolerance changed')
    require(c.get('replay_segments') == SEGMENTS, 'Replay population changed')
    for k,v in EXPECTED_RUNTIME.items():
        require(c.get('runtime',{}).get(k)==v, f'Wrong CT01 runtime: {k}')
    require(re.fullmatch(r'sha256:[0-9a-f]{64}',c.get('image_id','')), 'Invalid image identifier')
    require(re.fullmatch(r'[0-9a-f]{40}',c.get('source_commit','')), 'Invalid source commit')
    require(re.fullmatch(r'[0-9a-f]{64}',c.get('source_development_score_cache_sha256','')),
            'Missing score-cache digest')

    batch = c['batch_http_audits']
    require(set(batch) == {'train','validation'}, 'Unexpected replay partitions')
    maxima = {'train':validate_audit(batch['train'],7114,6996,'train'),
              'validation':validate_audit(batch['validation'],23544,23337,'validation'),
              'single':validate_audit(c['single_request_audit'],75,16,'single')}

    qualified = {CT:raw_ct}
    expected_hashes = c['docker_context_sha256']
    for context, relative in CONTEXT_TO_TRACKED.items():
        require(context in expected_hashes, f'Missing context hash: {context}')
        qualified[relative] = qualified_text(read_local(root,relative), expected_hashes[context], relative)
    for key, relative in REPORT_LINKS.items():
        evidence = qualified_text(read_local(root,relative), c.get(key), relative)
        if relative in qualified:
            require(qualified[relative] == evidence, f'Inconsistent report hashes: {relative}')
        qualified[relative] = evidence

    sv = json.loads(qualified[SV02])
    pk = json.loads(qualified[PK])
    manifest = json.loads(qualified[MAN])
    require(sv.get('api_demo_qualified') is True and sv.get('production_approved') is False,
            'SV02 qualification mismatch')
    require(pk.get('bundle_manifest') == manifest, 'PK01 manifest mismatch')
    require(pk.get('production_approved') is False and manifest.get('production_approved') is False,
            'Packaging incorrectly marked production approved')
    for rel,h in {**manifest['inference_source_sha256'],**sv['service_source_sha256']}.items():
        require(rel in qualified and digest(qualified[rel]) == h, f'Inconsistent serving source: {rel}')
    bundle_hashes = manifest['bundle_files']
    for rel,h in bundle_hashes.items():
        require(expected_hashes.get('artifacts/model_packaging/C01_cuda/bundle/'+rel)==h,
                f'Bundle provenance mismatch: {rel}')
        require(expected_hashes.get('registry_model/artifacts/bundle/'+rel)==h,
                f'Registry provenance mismatch: {rel}')
    tags = c['registry_replica']['tags']
    require(c['registry_replica']['name']=='AssetIQ_C01_CUDA_Experimental' and
            exact_int(c['registry_replica']['version'],1), 'Wrong replica identity')
    require(tags.get('checkpoint_sha256')==manifest['checkpoint_sha256'] and
            tags.get('frozen_protocol_sha256')==manifest['frozen_protocol_sha256'] and
            tags.get('production_approved')=='false' and tags.get('cpu_fallback')=='false' and
            tags.get('inference_device')=='cuda', 'Replica tags do not match the qualified contract')
    require(sv.get('registry_uri')==c['registry_uri'] and sv.get('model_execution_batch_size')==512,
            'Serving registry or batch provenance mismatch')
    require(sv.get('source_packaging_report_sha256')==c['source_packaging_report_sha256'] and
            sv.get('source_bundle_manifest_sha256')==c['source_bundle_manifest_sha256'] and
            sv.get('source_readiness_report_sha256')==c['source_readiness_report_sha256'] and
            sv.get('baseline_sv01_report_sha256')==c['source_sv01_report_sha256'], 'Inconsistent SV02 links')

    # Notebook source is a reconstruction recipe, not a hash covered by the historical CT01 report.
    qualified[BUILD_NOTEBOOK] = validate_notebook(root)
    summary = {
        'gate_id':'CI01','qualified_for_experimental_source_delivery':True,'production_approved':False,
        'gpu_tests_rerun_by_this_gate':False,'gpu_evidence_report':CT,
        'gpu_evidence_report_sha256':digest(raw_ct),'qualified_source_commit':c['source_commit'],
        'qualified_local_image_id':c['image_id'],'registry_uri':c['registry_uri'],
        'observations':30658,'scored_observations':30333,'single_request_observations':75,
        'single_request_scored':16,'maximum_absolute_score_differences':maxima,
        'verified_tracked_context_file_count':len(CONTEXT_TO_TRACKED),
        'unavailable_context_hashes_not_recomputed':sorted(set(expected_hashes)-set(CONTEXT_TO_TRACKED)),
        'held_out_data_opened':False,'model_weights_included':False,'registry_database_included':False,
        'delivery_kind':'experimental_source_and_evidence_only','image_uploaded':False,
        'notebook_outputs_removed':True,
    }
    return summary, qualified


def git(root,*args):
    return subprocess.run(['git',*args],cwd=Path(root),check=True,capture_output=True,text=True).stdout.strip()


def verify_commit_lineage(root, summary):
    try:
        git(root,'merge-base','--is-ancestor',summary['qualified_source_commit'],'HEAD')
    except subprocess.CalledProcessError as exc:
        raise GateError('CT01 source commit is not in HEAD history. Use a full checkout / non-squash merge, or rerun CT01 against the merged source.') from exc
    return git(root,'rev-parse','HEAD')


def deliver(root, output, summary, files):
    root, output = Path(root).resolve(), Path(output).resolve()
    allowed = (root/'artifacts/ci_delivery').resolve()
    require(allowed.is_relative_to(root) and output.is_relative_to(allowed) and output != allowed,
            'Output must be a new subdirectory of ignored artifacts/ci_delivery')
    output.mkdir(parents=True,exist_ok=False)
    for rel, data in sorted(files.items()):
        target = output/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    summary = dict(summary)
    summary['delivered_sha256'] = {p:digest(data) for p,data in sorted(files.items())}
    summary['created_utc'] = datetime.now(timezone.utc).isoformat()
    summary['github_run_id'] = os.getenv('GITHUB_RUN_ID')
    summary['github_run_attempt'] = os.getenv('GITHUB_RUN_ATTEMPT')
    summary['limitations'] = [
        'CPU CI and historical CT01 evidence only; no fresh GPU qualification or independent attestation.',
        'No checkpoint weights, raw/processed datasets, original registry DB or Docker image are delivered.',
        'Recreate the full context locally with the verified bundle/registry and run CT01 before deploying.',
        'LF/CRLF normalization reproduces exact recorded hashes for known tracked text files only.',
        'Experimental offline demo; not production approved and not an Azure deployment.',
    ]
    (output/'delivery_manifest.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,help='Optional fresh source-only artifact directory under artifacts/ci_delivery')
    args=parser.parse_args()
    try:
        summary, files=verify_evidence(args.root)
        summary['delivery_commit'] = verify_commit_lineage(args.root,summary)
        if args.output:
            summary = deliver(args.root,args.output,summary,files)
        print(json.dumps(summary,indent=2,allow_nan=False))
    except (GateError, KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'CI01 delivery blocked: {exc}\n')


if __name__=='__main__':
    main()

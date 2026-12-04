#!/usr/bin/env python3
"""Compare raw bucket graphs to one frozen eager PyTorch flow on stored inputs.

CPU only. Sampled comparisons are not a proof of universal semantic equivalence,
nor an audio-quality assessment. Inventory oracle files are never modified.
"""
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import traceback

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
INVENTORY = PROJECT / 'research_20261107/bucket_inventory_2to5s'
PREPARE = INVENTORY / 'prepare_reused_buckets.py'
UPSTREAM = Path('/tmp/ZipVoice')
CKPT = Path('/tmp/zv_ckpt')
BUCKETS = list(range(448, 1025, 64))
KEYS = ('t', 'x', 'text_condition', 'speech_condition', 'guidance_scale', 'pad_mask')
THRESHOLD = 1e-5
EXPECTED_WEIGHTS = '6a2580c60d47997be75e0b945740169efa2c151cb7f4f0c1b63ddd6ab76dd789'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    fd, temp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def head():
    return subprocess.run(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], check=True,
                          capture_output=True, text=True).stdout.strip()


def raw_path(b):
    path = INVENTORY / ('build_%d' % b) / 'softplus.onnx'
    return path if path.is_file() else ROOT / 'sources' / str(b) / 'softplus.onnx'


def fingerprint(paths):
    out = {}
    for p in paths:
        try:
            out[str(p)] = {'sha256': digest(p)}
        except OSError as exc:
            out[str(p)] = {'error': '%s: %s' % (type(exc).__name__, exc)}
    return out


def metric(reference, actual):
    a = np.asarray(reference, dtype=np.float64).ravel()
    b = np.asarray(actual, dtype=np.float64).ravel()
    if a.shape != b.shape or not a.size:
        raise ValueError('output shape mismatch or empty valid region')
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    if not finite:
        return {'finite': False, 'cosine': None, 'relative_rmse': None, 'max_abs': None}
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {'finite': True, 'cosine': float(np.dot(a, b) / (na * nb + 1e-30)),
            'relative_rmse': float(np.linalg.norm(a - b) / (na + 1e-30)),
            'max_abs': float(np.max(np.abs(a - b)))}


def run_bucket(b, flow, provenance):
    raw = raw_path(b)
    oracle = INVENTORY / ('build_%d' % b) / 'oracle_cases.npz'
    report = {'bucket': b, 'raw_source': str(raw), 'oracle': str(oracle),
              'source_sha256': provenance[str(raw)]['sha256'],
              'oracle_sha256': provenance[str(oracle)]['sha256'], 'cases': [], 'passed': False,
              'gold_comparison_note': 'Diagnostic only; not-equivalent means difference >= 1e-5 or non-finite, not a replacement gold.'}
    session = None
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.log_severity_level = 3
        session = ort.InferenceSession(str(raw), options, providers=['CPUExecutionProvider'])
        names = [x.name for x in session.get_inputs()]
        if len(names) != 6:
            raise ValueError('raw ONNX must have six ordered inputs')
        report['ort_input_names_in_order'] = names
        with np.load(str(oracle), allow_pickle=False) as data, torch.inference_mode():
            for i in range(3):
                inputs = [data['c%d_%s' % (i, key)].copy() for key in KEYS]
                mask = inputs[5].reshape(-1)
                if mask.size != b or not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
                    raise ValueError('case %d has invalid binary pad_mask' % i)
                valid = int(np.count_nonzero(mask))
                if not 0 < valid <= b or not (mask[:valid] == 1).all() or not (mask[valid:] == 0).all():
                    raise ValueError('case %d mask is not a contiguous valid prefix' % i)
                t_key = 'c%d_T_val' % i
                if t_key in data and int(np.asarray(data[t_key]).reshape(-1)[0]) != valid:
                    raise ValueError('case %d T_val differs from actual mask' % i)
                gold = data['c%d_expected' % i].copy()
                eager = flow(*(torch.from_numpy(x) for x in inputs))
                if not isinstance(eager, torch.Tensor):
                    raise TypeError('prepare_flow() must return a flow yielding one Tensor')
                eager_array = eager.detach().cpu().numpy()
                raw_out = session.run(None, dict(zip(names, inputs)))
                if len(raw_out) != 1:
                    raise ValueError('expected one ONNX output')
                raw_metric = metric(eager_array[:, :valid], raw_out[0][:, :valid])
                gold_metric = metric(eager_array[:, :valid], gold[:, :valid])
                raw_ok = raw_metric['finite'] and raw_metric['relative_rmse'] < THRESHOLD
                gold_ok = gold_metric['finite'] and gold_metric['relative_rmse'] < THRESHOLD
                report['cases'].append({'index': i, 'valid_t': valid, 'T_val_present': t_key in data,
                    'inputs_sha256': {k: hashlib.sha256(a.tobytes(order='C')).hexdigest()
                                      for k, a in zip(KEYS, inputs)},
                    'raw_vs_eager': raw_metric, 'raw_vs_eager_passed': raw_ok,
                    'old_expected_vs_eager': gold_metric,
                    'old_expected_status': 'within_diagnostic_threshold' if gold_ok else 'not-equivalent'})
        report['passed'] = len(report['cases']) == 3 and all(c['raw_vs_eager_passed'] for c in report['cases'])
    except Exception as exc:
        report['error'] = '%s: %s' % (type(exc).__name__, exc)
        report['traceback'] = traceback.format_exc()
    finally:
        del session
        gc.collect()
    atomic_json(ROOT / ('torch_family_%d.json' % b), report)
    errors = [c['raw_vs_eager']['relative_rmse'] for c in report['cases']
              if c['raw_vs_eager']['relative_rmse'] is not None]
    print('TORCH_FAMILY bucket=%d max_raw_vs_eager_rrmse=%s passed=%s' %
          (b, max(errors) if errors else 'unavailable', report['passed']), flush=True)
    return report


def main():
    torch.set_num_threads(2)
    files = [Path(__file__).resolve(), PREPARE, PROJECT / 'export_masked.py',
             PROJECT / 'fold_shape_chain.py', PROJECT / 'fix_softplus.py',
             CKPT / 'model.safetensors', CKPT / 'model.json', CKPT / 'tokens.txt']
    files += [UPSTREAM / 'zipvoice' / p for p in ('models/modules/zipformer.py',
              'models/modules/scaling.py', 'utils/scaling_converter.py',
              'models/zipvoice_distill.py', 'utils/common.py')]
    for b in BUCKETS:
        files += [raw_path(b), INVENTORY / ('build_%d' % b) / 'oracle_cases.npz']
    report = {'passed': False, 'threshold_raw_vs_eager_relative_rmse': THRESHOLD,
              'scope': 'Three stored cases per bucket; not universal semantic proof or human audio quality.',
              'start_files': fingerprint(files), 'buckets': []}
    try:
        report['start_head'] = head()
        missing = [name for name, info in report['start_files'].items() if 'error' in info]
        if missing:
            raise RuntimeError('missing or unreadable input(s): ' + ', '.join(missing))
        if report['start_files'][str(CKPT / 'model.safetensors')]['sha256'] != EXPECTED_WEIGHTS:
            raise RuntimeError('checkpoint differs from expected SHA256')
        spec = importlib.util.spec_from_file_location('zipvoice_prepare_reused_buckets', PREPARE)
        if not spec or not spec.loader:
            raise RuntimeError('cannot import prepare_reused_buckets.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        flow = module.prepare_flow()
        flow.eval()
        for b in BUCKETS:
            report['buckets'].append(run_bucket(b, flow, report['start_files']))
    except Exception as exc:
        report['error'] = '%s: %s' % (type(exc).__name__, exc)
        report['traceback'] = traceback.format_exc()
    finally:
        report['end_files'] = fingerprint(files)
        try:
            report['end_head'] = head()
        except Exception as exc:
            report['end_head_error'] = '%s: %s' % (type(exc).__name__, exc)
        report['unchanged'] = (report['start_files'] == report['end_files'] and
                               report.get('start_head') is not None and
                               report.get('start_head') == report.get('end_head'))
        report['passed'] = (not report.get('error') and report['unchanged'] and
                            len(report['buckets']) == len(BUCKETS) and
                            all(row['passed'] for row in report['buckets']))
        atomic_json(ROOT / 'torch_family_validation.json', report)
    print('TORCH_FAMILY total_pass=%s unchanged=%s' % (report['passed'], report['unchanged']), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

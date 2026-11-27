"""Paired SDF fits with identical training, resampling and validation points."""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import runpy
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
APP = Path(__file__).resolve().parents[1]
BUNDLE = APP.parent/'MultiAxisFieldGenerator'
sys.path.insert(0,str(BUNDLE/'runtime'))
import numpy as np
import torch
import sdf_sampling
from preview_sdf_points import classify
from compare_sdf_points import compare


class Tee:
    def __init__(self,stream,file): self.stream,self.file=stream,file
    def write(self,text):
        self.stream.write(text); self.file.write(text); self.file.flush()
    def flush(self): self.stream.flush(); self.file.flush()


def run(validation,output):
    if output.exists(): raise FileExistsError(output)
    source = json.loads((validation/'report.json').read_text())
    output.mkdir(parents=True)
    cache = output/'shared_boundary_samples'
    cache.mkdir()
    reference_sampler = sdf_sampling.surface_samples
    shared, counter, active = {}, [0], ['constant']
    def paired_sampler(vertices,faces,spacing,rng,perturb_mm):
        index = counter[0]; counter[0] += 1
        if active[0] == 'constant':
            surface,perturbed = reference_sampler(vertices,faces,spacing,rng,perturb_mm)
            shared[index] = (surface.copy(),perturbed.copy())
            np.savez_compressed(cache/f'{index:03d}.npz',surface=surface,perturbed=perturbed)
        else:
            surface,perturbed = shared[index]
            # Consume the same NumPy draws as the original sampler. This also
            # keeps held-out validation queries identical between both arms.
            replay = surface + rng.normal(scale=perturb_mm,size=surface.shape)
            if not np.array_equal(replay,perturbed): raise AssertionError('Boundary RNG differs between arms')
        return surface.copy(),perturbed.copy()
    sdf_sampling.surface_samples = paired_sampler
    try:
        for arm,decay_step in (('constant',0),('decay',5000)):
            folder = output/arm; folder.mkdir()
            active[0],counter[0] = arm,0
            args = ['builder','--kind','sdf','--mesh',source['mesh'],'--output',str(folder/'sdf.pt'),
                '--width','256','--layers','5','--frequency','30','--steps','10000',
                '--samples','32768','--validation-samples','4096','--batch','2048',
                '--learning-rate','1e-4','--gradient-weight','.1','--near-surface-mm','1',
                '--up-axis','z','--seed','42','--device','cuda','--sampling','grid-surface',
                '--volume-spacing','2.5','--surface-spacing','2','--resample-every','1000',
                '--lr-decay-step',str(decay_step),'--lr-decay-factor','.2',
                '--validate-every','500','--checkpoint-selection','best-validation']
            with (folder/'training.log').open('w') as log, contextlib.redirect_stdout(Tee(sys.stdout,log)):
                sys.argv = args
                runpy.run_path(str(BUNDLE/'runtime/build_checkpoint.py'),run_name='__main__')
            gc.collect(); torch.cuda.empty_cache()
    finally:
        sdf_sampling.surface_samples = reference_sampler
    analyze(validation,output,len(shared))


def analyze(validation,output,shared_count=None):
    source = json.loads((validation/'report.json').read_text())
    fits = [json.loads((output/arm/'sdf.build.json').read_text()) for arm in ('constant','decay')]
    prefix = [[r for r in fit['history'] if r['step']<=5000] for fit in fits]
    checks = dict(shared_boundary_refreshes=shared_count if shared_count is not None else len(list((output/'shared_boundary_samples').glob('*.npz'))),
                  exact_training_prefix_through_5000=prefix[0]==prefix[1])
    if not checks['exact_training_prefix_through_5000']: raise AssertionError('Training prefix differs')
    validation_prefix = [[r for r in fit['validation_history'] if r['step']<=5000] for fit in fits]
    checks['validation_prefix_matches_within_roundoff'] = all(
        a.keys()==b.keys() and all(np.isclose(a[k],b[k],rtol=1e-12,atol=1e-12) for k in a)
        for a,b in zip(*validation_prefix)) and len(validation_prefix[0])==len(validation_prefix[1])
    if not checks['validation_prefix_matches_within_roundoff']: raise AssertionError('Validation prefix differs')
    for suffix in ('.samples.npz','.validation.npz'):
        with np.load(output/'constant'/('sdf'+suffix)) as first, np.load(output/'decay'/('sdf'+suffix)) as second:
            if first.files != second.files or not all(
                np.array_equal(first[k],second[k]) if k in ('points_mm','group_sizes') else
                np.allclose(first[k],second[k],rtol=0,atol=1e-10) for k in first.files):
                raise AssertionError(f'Paired sample file differs: {suffix}')
            if suffix == '.validation.npz':
                checks['maximum_validation_label_difference_mm'] = float(np.max(np.abs(first['true_values_mm']-second['true_values_mm'])))
    checks['identical_initial_and_validation_queries'] = True
    (output/'pair_checks.json').write_text(json.dumps(checks,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    for label,fit,color in zip(('Constant LR 1e-4','Decay to 2e-5 after 5,000'),fits,('#1976d2','#e07818')):
        rows=fit['history']; held=fit['validation_history']
        axes[0].plot([r['step'] for r in rows],[r['scalar_mse'] for r in rows],'.-',label=label,color=color)
        axes[1].plot([r['step'] for r in held],[r['mae_mm'] for r in held],'.-',label=label,color=color)
    axes[0].set_yscale('log'); axes[0].set_ylabel('Training distance MSE (normalized)')
    axes[1].set_ylabel('Held-out mean distance error (mm)'); axes[1].set_xlabel('Optimizer step')
    for axis in axes:
        axis.axvline(5000,color='grey',linestyle='--',alpha=.7); axis.grid(alpha=.2); axis.legend()
    figure.suptitle('SDF learning-rate test: identical queries and initialization')
    figure.savefig(output/'training_comparison.png',dpi=170)
    plt.close(figure)
    for arm in ('constant','decay'):
        folder=output/arm
        classify(source['mesh'],folder/'sdf.final.pt',folder/'final_points')
    classify(source['mesh'],output/'decay/sdf.pt',output/'decay/best_points')
    compare(output/'constant/final_points',output/'decay/final_points',output/'comparison_final',allow_training_change=True)
    compare(output/'constant/final_points',output/'decay/best_points',output/'comparison_best',allow_training_change=True)
    print(json.dumps(dict(output=str(output),**checks)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--analyze-only',action='store_true',help='Analyze completed paired checkpoints without retraining.')
    args=parser.parse_args()
    (analyze if args.analyze_only else run)(args.validation.resolve(),args.output.resolve())

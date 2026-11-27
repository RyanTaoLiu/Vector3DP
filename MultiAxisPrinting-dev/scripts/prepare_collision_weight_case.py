"""Prepare a controlled collision-weight experiment from a completed case."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def prepare(source,output,end_weight,ramp_end_epoch=None):
    if output.exists(): raise FileExistsError(output)
    if end_weight <= 0: raise ValueError('Collision weight must be positive.')
    original=json.loads((source/'job.json').read_text())
    job=json.loads(json.dumps(original))
    if job['training'].get('replay_results'): raise ValueError('This comparison requires replay to be disabled.')
    schedule=job['training']['collision_weight_schedule']
    first_epoch,first_weight=map(float,schedule[0].split(':'))
    last_epoch=job['training']['epochs'] if ramp_end_epoch is None else ramp_end_epoch
    first_epoch=int(first_epoch)
    if not first_epoch < last_epoch <= job['training']['epochs']:
        raise ValueError('Ramp end must be after its start and within the training epochs.')
    job['training']['collision_weight']=end_weight
    job['training']['collision_weight_schedule']=[f'{e}:{first_weight+(end_weight-first_weight)*(e-first_epoch)/(last_epoch-first_epoch):.17g}'
                                                   for e in range(first_epoch,last_epoch+1)]
    expected=json.loads(json.dumps(job))
    expected['training']['collision_weight']=original['training']['collision_weight']
    expected['training']['collision_weight_schedule']=original['training']['collision_weight_schedule']
    assert expected==original
    files=('model.obj','fea.vtu','stress.txt','fea_export.json','tools/training.json','tools/validation.json')
    for file in files:
        if not (source/file).is_file(): raise FileNotFoundError(source/file)
    initializer=source/'run/inputs/initializer.pt'
    if not initializer.is_file(): raise FileNotFoundError(initializer)
    output.mkdir(parents=True)
    hashes={}
    for file in files:
        destination=output/file
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/file,destination)
        hashes[file]=hashlib.sha256(destination.read_bytes()).hexdigest()
        assert hashes[file]==hashlib.sha256((source/file).read_bytes()).hexdigest()
    initial_out=output/'run/inputs/initializer.pt'
    initial_out.parent.mkdir(parents=True)
    shutil.copy2(initializer,initial_out)
    if initializer.with_suffix('.build.json').exists():
        shutil.copy2(initializer.with_suffix('.build.json'),initial_out.with_suffix('.build.json'))
    if (source/'run/cache').is_dir(): shutil.copytree(source/'run/cache',output/'run/cache')
    (output/'job.json').write_text(json.dumps(job,indent=2))
    protocol=dict(source=str(source),output=str(output),
        parameter_changes=['training.collision_weight','training.collision_weight_schedule'],
        collision_weight=end_weight,first_weight=first_weight,ramp_end_epoch=last_epoch,
        same_untrained_planar_initializer=True,trained_checkpoint_reused=False,replay_enabled=False,
        initializer_sha256=hashlib.sha256(initial_out.read_bytes()).hexdigest(),
        sdf_checkpoint=job['model']['sdf_checkpoint'],
        sdf_sha256=hashlib.sha256(Path(job['model']['sdf_checkpoint']).read_bytes()).hexdigest(),input_sha256=hashes)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-weight',type=float,default=30000.)
    parser.add_argument('--ramp-end-epoch',type=int,help='Epoch at which the target weight is reached; defaults to the final training epoch.')
    args=parser.parse_args()
    prepare(args.source.resolve(),args.output.resolve(),args.end_weight,args.ramp_end_epoch)

"""Prepare two standalone tester settings from a completed field job; no training.

Both fit a fresh planar initializer and can reuse a saved collision SDF. Main optimization settings
come from the source run, so only the initializer orientation differs.
"""
import argparse
import json
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / 'src'))


def prepare(source, output, sdf_checkpoint=None):
    from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField

    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    config = json.loads((source/'run/config.json').read_text(encoding='utf-8'))
    job = json.loads((source/'job.json').read_text(encoding='utf-8'))
    field = json.loads((source/'fea_export.json').read_text(encoding='utf-8'))
    model = source/'fea.vtu'
    if not model.is_file():
        raise FileNotFoundError(model)
    if config.get('collision_training_enabled'):
        raise ValueError('Choose the collision-disabled stress baseline for this comparison.')
    # The public interface currently uses the runtime's fixed default seed.
    if config['seed'] != 42:
        raise ValueError('The interface uses seed 42; choose a source with seed 42.')
    Parameters = FiveAxisStressField.Parameters
    values = {key: config[key] for key in Parameters.model_fields if key in config}
    for parameter, key in dict(grid_spacing_mm='grid_spacing',
            support_angle_deg='support_angle', base_alignment_weight='base_weight',
            base_anchor_weight='anchor_weight', save_every_epochs='save_every',
            snapshot_every_epochs='snapshot_every', validate_every_epochs='validate_every').items():
        values[parameter] = config[key]
    spec = config['field_spec']
    values.update(network_width=spec['width'], network_layers=spec['layers'],
        frequency_mode='Manual', network_frequency=spec['frequency'],
        action='Train and load field', initializer_mode='Build new',
        initializer_checkpoint='.', initializer_save_path='.',
        collision_training=True, collision_weight=10000.,
        collision_tool_preset='Bundled ABB enclosure (approximate)',
        training_tool='.', validation_tool='.', generate_layers=True)
    if sdf_checkpoint is not None:
        sdf_checkpoint=sdf_checkpoint.expanduser().resolve()
        if not sdf_checkpoint.is_file():
            raise FileNotFoundError(sdf_checkpoint)
        values.update(sdf_mode='Load saved',sdf_checkpoint=sdf_checkpoint)
    builder = job.get('builders', {}).get('initializer', {})
    for parameter, key in dict(initializer_steps='steps',
            initializer_learning_rate='learning_rate', initializer_gradient_weight='gradient_weight').items():
        if key in builder:
            values[parameter] = builder[key]
    selected_field = ('c:' if field['association'] == 'cell' else 'p:') + field['field']
    cases = {}
    for name, orientation in (('stress_planar', 'Stress-informed planar'),
                              ('z_planar', 'Build axis planar')):
        params = Parameters(**dict(values, up_axis='z', initializer_orientation=orientation,
                                   output_folder=output/(name+'_results')))
        cases[name] = dict(model=str(model), field=selected_field,
                           parameters=params.model_dump(mode='json'))
    differences = [key for key in cases['stress_planar']['parameters']
                   if cases['stress_planar']['parameters'][key] != cases['z_planar']['parameters'][key]]
    assert set(differences) == {'initializer_orientation', 'output_folder'}, differences
    output.mkdir(parents=True, exist_ok=False)
    for name, settings in cases.items():
        (output/(name+'.json')).write_text(json.dumps(settings, indent=2), encoding='utf-8')
    protocol = dict(source_job=str(source), cases=list(cases), parameter_differences=differences,
        seed=config['seed'],
        initialization='Fresh fitted planar fields, not continuation from trained checkpoints.',
        collision='Enabled from epoch 1, weight 10000.',
        sdf_checkpoint=str(sdf_checkpoint) if sdf_checkpoint else None,
        sdf_policy='Reuse the same geometry-checked saved checkpoint.' if sdf_checkpoint else 'Fit an SDF independently with identical settings and seed.',
        tool='Bundled approximate ABB head enclosure, matching the earlier collision probe.',
        training=dict(epochs=values['epochs'], epoch_mode=values['epoch_mode'],
            steps_per_epoch=values.get('steps_per_epoch'), stress_region=values['stress_region'],
            stress_sampling=values['stress_sampling'], learning_rate=values['learning_rate'],
            decay_every_epochs=values['learning_rate_decay_every_epochs'],
            decay_factor=values['learning_rate_decay_factor']),
        source_runtime_hashes=config['source_sha256'],
        note='Settings retain the recorded source-run batching and regularization schedule. New interface forms use current defaults. No training has been launched.')
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(json.dumps(dict(settings_folder=str(output), **protocol), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_job', type=Path, help='Completed collision-disabled job folder.')
    parser.add_argument('--output', type=Path, required=True, help='New folder for the two tester settings.')
    parser.add_argument('--sdf-checkpoint',type=Path,help='Reuse this saved SDF in both cases; geometry is checked by the worker.')
    args = parser.parse_args()
    prepare(args.source_job, args.output,args.sdf_checkpoint)


if __name__ == '__main__':
    main()

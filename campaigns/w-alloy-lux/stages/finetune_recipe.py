"""Apply the clean seed-1 training recipe to the pinned engine trainer."""

import json
import os
import sys
from pathlib import Path


def recipe_arguments(arguments):
    arguments = list(arguments)
    options = {
        '--batch-size': '8', '--seed': '1',
    }
    for option, value in options.items():
        if option not in arguments:
            arguments.extend((option, value))
    for option, value in (('--epochs', '150'), ('--early-stopping-patience', '12'), ('--lr', '1e-5')):
        if option in arguments:
            arguments[arguments.index(option) + 1] = value
        else:
            arguments.extend((option, value))
    for option, value in (('--energy-weight', '1'), ('--force-weight', '1'),
                          ('--shear-stress-weight', '3')):
        if option in arguments:
            arguments[arguments.index(option) + 1] = value
        else:
            arguments.extend((option, value))
    if '--magnetic-moment-head' in arguments and '--train-at-predicted-moments' not in arguments:
        arguments.append('--train-at-predicted-moments')
    dataset = Path(arguments[arguments.index('--dataset') + 1])
    validation = dataset.with_name('validation.extxyz')
    if validation.is_file() and '--validation-dataset' not in arguments:
        arguments.extend(('--validation-dataset', str(validation)))
    return arguments


def main(arguments=None):
    import torch
    import hydragnn.models.create as create
    from matsim_agents.core.seeding import stream_seed
    from matsim_agents.backends.mlip.training import finetune_hydragnn_newhead as trainer

    arguments = recipe_arguments(sys.argv[1:] if arguments is None else arguments)
    initializer = Path(os.environ.get('WALLOY_RECIPE_INIT') or arguments[arguments.index('--gfm-logdir') + 1])
    metadata = json.loads((initializer / 'newhead.json').read_text())
    trainer._target_scales = lambda graphs: (metadata['f_scale'], metadata['e_scale'])
    trainer._stress_scale = lambda graphs: metadata['s_scale']
    trainer._shear_stress_scale = lambda graphs: metadata['sd_scale']
    seed = int(arguments[arguments.index('--seed') + 1])
    original_create = create.create_model_config

    def seeded_create(*args, **kwargs):
        original_seed = torch.manual_seed
        torch.manual_seed = lambda value: original_seed(stream_seed(seed, 'hydragnn-init') % 2**63)
        try:
            return original_create(*args, **kwargs)
        finally:
            torch.manual_seed = original_seed

    create.create_model_config = seeded_create
    try:
        return trainer.main(arguments)
    finally:
        create.create_model_config = original_create


if __name__ == '__main__':
    raise SystemExit(main())
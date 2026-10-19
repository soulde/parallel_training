"""Prepare AMP/RSI full named-joint NPZ files without modifying source motions."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    files = sorted(args.source.glob('*.npz'))
    if not files:
        raise ValueError('No NPZ motions found')
    args.output.mkdir(parents=True)
    records = []
    for source in files:
        with np.load(source, allow_pickle=False) as data:
            for key in ('closed_chain_converged', 'closed_chain_transition_valid'):
                if key in data and not data[key].all():
                    raise ValueError(f'{source}: contains invalid {key}')
            payload = {key: data[key].copy() for key in (
                'schema_version', 'quaternion_order', 'fps', 'body_names',
                'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')}
            for key in ('joint_names', 'joint_types', 'joint_pos_offsets',
                        'joint_vel_offsets', 'joint_pos', 'joint_vel'):
                payload[key] = data['rsi_' + key].copy()
        target = args.output / ('amp_' + source.stem + '_valid_000.npz')
        np.savez_compressed(target, **payload)
        records.append({'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'output': target.name, 'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    (args.output / 'provenance.json').write_text(json.dumps(records, indent=2) + '\n')
    print(f'Prepared {len(records)} full-joint AMP/RSI motions in {args.output}')


if __name__ == '__main__':
    main()

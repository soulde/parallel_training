"""Estimate body-frame command limits from the AMP reference motions."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PATTERN = r'amp_.*\.npz'
velocities, sources = [], []
for path in sorted((ROOT / 'data/ball45_mujoco_limited_ramped_20261019').glob('*.npz')):
    if not re.fullmatch(PATTERN, path.name):
        continue
    with np.load(path, allow_pickle=False) as record:
        body_id = list(record['body_names']).index('pelvis')
        fps = float(record['fps'])
        window = round(fps)
        position = record['body_pos_w'][:, body_id].astype(float)
        quaternion = record['body_quat_w'][:, body_id]
        if str(record['quaternion_order']) == 'wxyz':
            quaternion = quaternion[:, [1, 2, 3, 0]]
        rotation = Rotation.from_quat(quaternion)
        start_rotation = rotation[:-window]
        end_rotation = rotation[window:]
        midpoint_rotation = start_rotation * Rotation.from_rotvec(
            (start_rotation.inv() * end_rotation).as_rotvec() * 0.5
        )
        displacement_w = (position[window:] - position[:-window]) / (window / fps)
        velocity_body = midpoint_rotation.inv().apply(displacement_w)
        angular_velocity_body = rotation.inv().apply(
            record['body_ang_vel_w'][:, body_id].astype(float)
        )
        yaw_windows = np.lib.stride_tricks.sliding_window_view(
            angular_velocity_body[:, 2], window + 1
        ).mean(axis=-1)
        velocities.append(np.column_stack((velocity_body[:, 0], velocity_body[:, 1], yaw_windows)))
    sources.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
values = np.concatenate(velocities)
limits = np.quantile(values, [.01, .99], axis=0)
result = {
    'method': 'Frame-weighted 1st/99th percentiles of 1-second root-link velocity windows; linear XY rotated by midpoint full-body orientation and angular Z averaged in body coordinates.',
    'motion_file_pattern': PATTERN,
    'ranges': {key: np.round(limits[:, i], 3).tolist() for i, key in enumerate(('lin_vel_x', 'lin_vel_y', 'ang_vel_z'))},
    'window_count': len(values), 'sources': sources,
}
output = ROOT / 'src/parallel_training/parallel_training/tasks/amp/config/parallel/body_command_ranges.json'
if output.exists():
    previous = json.loads(output.read_text())
    if previous.get('range_selection', '').startswith('User override'):
        result['measured_ranges'] = result['ranges']
        result['ranges'] = previous['ranges']
        result['range_selection'] = previous['range_selection']
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result['ranges']))
print(f'{len(sources)} motions, {len(values)} windows; wrote {output}')

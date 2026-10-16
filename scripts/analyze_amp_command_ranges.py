"""Read-only motion analysis; write heading-command limits and source provenance."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PATTERN = r'amp_(?!walk_sideway)(?!.*__A236(?:_|\.)).*\.npz'
velocities, sources = [], []
for path in sorted((ROOT / 'data/closed_chain_tuned_amp_20261008').glob('*.npz')):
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
        rotation = Rotation.from_quat(quaternion).as_matrix()
        yaw = np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
        heading = (yaw[window:] + yaw[:-window]) / 2
        displacement = (position[window:] - position[:-window]) / (window / fps)
        velocities.append(np.stack((
            np.cos(heading) * displacement[:, 0] + np.sin(heading) * displacement[:, 1],
            -np.sin(heading) * displacement[:, 0] + np.cos(heading) * displacement[:, 1],
            (yaw[window:] - yaw[:-window]) / (window / fps),
        ), axis=1))
    sources.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
values = np.concatenate(velocities)
limits = np.quantile(values, [.01, .99], axis=0)
result = {
    'method': 'Frame-weighted 1st/99th percentiles of 1-second displacement/yaw-rate windows; XY rotated by midpoint heading.',
    'motion_file_pattern': PATTERN,
    'ranges': {key: np.round(limits[:, i], 3).tolist() for i, key in enumerate(('lin_vel_x', 'lin_vel_y', 'ang_vel_z'))},
    'window_count': len(values), 'sources': sources,
}
output = ROOT / 'source/parallel_training/parallel_training/tasks/amp/config/parallel/heading_command_ranges.json'
if output.exists():
    previous = json.loads(output.read_text())
    if previous.get('range_selection', '').startswith('User override'):
        result['measured_ranges'] = result['ranges']
        result['ranges'] = previous['ranges']
        result['range_selection'] = previous['range_selection']
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result['ranges']))
print(f'{len(sources)} motions, {len(values)} windows; wrote {output}')

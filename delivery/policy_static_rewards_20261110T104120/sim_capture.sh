#!/usr/bin/env bash
set -euo pipefail
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><Peers><Peer address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>'
cd /home/jvwei/robot_deploy_real
export PYTHONPATH=/home/jvwei/robot_deploy_real/src
export STALL_OUTPUT=/home/jvwei/parallel_training/delivery/policy_static_rewards_20261110T104120/live.npz
exec /home/jvwei/env_isaaclab/bin/python /home/jvwei/parallel_training/scripts/diagnose_sim2sim_stall.py --config-path /home/jvwei/robot_deploy_real/configs/parallel_amp_motor_flat --config-name sim2sim_run xml=/home/jvwei/robot_deploy_real/outputs/sim2sim_no_left_a026_30000_20261110T103016/model.xml runtime.dds.domain_id=73 runtime.viser.port=8081 runtime.simulation_dt=0.005

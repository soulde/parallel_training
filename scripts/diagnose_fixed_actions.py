"""Exercise the production environment with repeatable actions and no optimization."""
import os
import torch
from rsl_rl.runners import OnPolicyRunner


def fixed_rollout(self, **kwargs):
    generator = torch.Generator(device=self.env.device).manual_seed(12345)
    actions = torch.randn((64, self.env.num_envs, self.env.num_actions),
                          generator=generator, device=self.env.device)
    if os.environ.get("PARALLEL_DIAGNOSTIC_ZERO_ACTIONS") == "1":
        actions.zero_()
    with torch.inference_mode():
        for step in range(2500):
            self.env.step(actions[step % 64])
            if step % 100 == 0:
                print(f"[Fixed actions] step={step}/2500 no optimizer updates", flush=True)
    print("[Fixed actions] completed 2500 steps", flush=True)


OnPolicyRunner.learn = fixed_rollout
from parallel_training.scripts.train import main
main()

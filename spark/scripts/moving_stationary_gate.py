"""Run the separately frozen motion-gate follow-up on fresh official starting states."""
from pathlib import Path
from unittest.mock import patch

import moving_destination as frozen
from spark_bench.libero_pro.stationary_gate import gated_interrupt


ROOT = frozen.ROOT/'motion-gate'
MANIFEST = Path(__file__).resolve().parents[1]/'configs/moving_gate_tasks.json'
ARMS = ('stale', 'native', 'gated')


def rollout(case, folder, bddl, state_index, state, info, prompts, det, plan, sam, shifted, arm, video):
    frozen_rollout(case, folder, bddl, state_index, state, info, prompts, det, plan, sam, shifted, arm,
                   state_index == 30)


frozen_rollout = frozen.rollout
if __name__ == '__main__':
    with patch.multiple(frozen, ROOT=ROOT, MANIFEST=MANIFEST, ARMS=ARMS, rollout=rollout,
                        interrupt_destination=gated_interrupt):
        frozen.main()

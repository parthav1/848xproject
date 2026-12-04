"""playground.ipynb as a script: one RLBench task, one of its own instructions, executed by VoxPoser.
LLM: Qwen3-Coder-30B-A3B-Instruct behind a vLLM OpenAI-compatible server (VLLM_URL, e.g. http://gammagpu14:8000/v1).
Success is RLBench's task reward after execution (1.0 = success), written to results/<task>.json.
Run (from src/): xvfb-run -a -s "-screen 0 1280x1024x24" python run_demo.py PutRubbishInBin
"""
import json
import os
import sys

import numpy as np
import openai
from arguments import get_config
from interfaces import setup_LMP
from visualizers import ValueMapVisualizer
from envs.rlbench_env import VoxPoserRLBench
from utils import set_lmp_objects
from rlbench import tasks

openai.api_key = 'EMPTY'
openai.api_base = os.environ['VLLM_URL']
MODEL = 'Qwen3-Coder-30B-A3B-Instruct'  # vLLM --served-model-name

task_name = sys.argv[1]
np.random.seed(0)

config = get_config('rlbench')
for lmp_name, cfg in config['lmp_config']['lmps'].items():
    cfg['model'] = MODEL

visualizer = ValueMapVisualizer(config['visualizer'])
env = VoxPoserRLBench(visualizer=visualizer)
lmps, lmp_env = setup_LMP(env, config, debug=False)
voxposer_ui = lmps['plan_ui']

env.load_task(getattr(tasks, task_name))
descriptions, obs = env.reset()
set_lmp_objects(lmps, env.get_object_names())

instruction = np.random.choice(descriptions)
print('INSTRUCTION', instruction, flush=True)
voxposer_ui(instruction)

result = dict(task=task_name, instruction=str(instruction), reward=env.latest_reward,
              terminate=env.latest_terminate, success=env.latest_reward == 1.0)
os.makedirs('results', exist_ok=True)
with open(f'results/{task_name}.json', 'w') as f:
    json.dump(result, f, indent=2)
print('RESULT', result, flush=True)

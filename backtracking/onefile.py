"""Run a frozen module with checkpoints saved as a single model.safetensors.

At 1.5B the fp32 weights (6.2 GB) exceed transformers' default 5 GB shard size, so save_pretrained
splits them into model-0000N-of-0000M.safetensors. common.MODEL_FILES and every manifest expect one
model.safetensors, as every 0.5B checkpoint has, so a qualifying 1.5B checkpoint crashed while its hash
was recorded (runs/scale/starts, SFT seeds 48 and 53). This wrapper raises the shard limit, which changes
only the file layout of the saved weights, and then runs the named module unchanged:

  python -m backtracking.onefile <module> <arguments...>     e.g. onefile starts run --manifest M ...
  python -m backtracking.onefile --selftest                  (GPU) save Qwen2.5-1.5B and check the files
"""
import runpy
import sys


MAX_SHARD_SIZE = '50GB'


def patch():
    from transformers import PreTrainedModel

    original = PreTrainedModel.save_pretrained
    if getattr(original, 'onefile', False):
        return

    def save_pretrained(self, *args, **kwargs):
        kwargs.setdefault('max_shard_size', MAX_SHARD_SIZE)
        return original(self, *args, **kwargs)

    save_pretrained.onefile = True
    PreTrainedModel.save_pretrained = save_pretrained


def selftest():
    import inspect
    import shutil
    import tempfile
    from pathlib import Path

    import torch
    from transformers import PreTrainedModel

    from backtracking.common import digest
    from backtracking.policy import Policy, save

    assert 'max_shard_size' in inspect.signature(PreTrainedModel.save_pretrained).parameters
    patch()
    policy = Policy(Path('lab-storage/models/Qwen2.5-1.5B'))
    out = Path(tempfile.mkdtemp(dir='lab-storage/rl-checkpoints/cs2823_final'))
    try:
        save(policy, out / 'checkpoint')
        files = sorted(p.name for p in (out / 'checkpoint').iterdir())
        assert 'model.safetensors' in files and not any('-of-' in f for f in files), files
        reloaded = Policy(out / 'checkpoint')
        same = all(torch.equal(a, b) for a, b in zip(policy.model.state_dict().values(),
                                                    reloaded.model.state_dict().values()))
        assert same, 'reloaded weights differ'
        print('selftest passed: one model.safetensors,', round((out / 'checkpoint/model.safetensors').stat().st_size / 2**30, 2),
              'GiB; reloaded weights identical; sha256', digest(out / 'checkpoint/model.safetensors')[:12], flush=True)
    finally:
        shutil.rmtree(out)


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        patch()
        module = sys.argv[1]
        sys.argv = [f'backtracking.{module}'] + sys.argv[2:]
        runpy.run_module(f'backtracking.{module}', run_name='__main__', alter_sys=True)

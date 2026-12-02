"""Small helpers shared by the experiment and report modules."""
import hashlib
import json


MODEL_FILES = ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def digest(path):
    with path.open('rb') as handle:
        sha = hashlib.sha256()
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()

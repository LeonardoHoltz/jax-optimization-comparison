import os
from flax.serialization import to_bytes, from_bytes, msgpack_restore
from pathlib import Path

def save_checkpoint(state, path):
    """Saves the trainer state to a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "wb") as f:
        f.write(to_bytes(state))

def save_resume(path, parts):
    """Writes a resume point (a dict of pytrees and scalars). Written to a temp file and
    renamed, so a crash mid-write leaves the previous resume point intact."""
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(to_bytes(parts))
    os.replace(tmp, path)

def load_resume(path):
    """The raw dict save_resume wrote, or None if there is none. Rebuild typed pytrees with
    flax.serialization.from_state_dict(template, raw[name])."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return msgpack_restore(f.read())

def load_checkpoint(state, path):
    """Loads the trainer state from a file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint found at {path}")
        
    with open(path, "rb") as f:
        return from_bytes(state, f.read())

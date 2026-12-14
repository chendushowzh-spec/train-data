"""Download and locate the official SAM 3 checkpoint from ModelScope."""
from pathlib import Path

DEFAULT_MODELSCOPE_ID = "facebook/sam3"
CHECKPOINT_NAME = "sam3.pt"


def find_checkpoint(snapshot_dir):
    """Find sam3.pt in a ModelScope snapshot or accept a direct checkpoint path."""
    root = Path(snapshot_dir).expanduser()
    if root.is_file():
        if root.name != CHECKPOINT_NAME:
            raise FileNotFoundError(f"Expected {CHECKPOINT_NAME}, got: {root}")
        return root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"ModelScope snapshot directory does not exist: {root}")

    direct = root / CHECKPOINT_NAME
    if direct.is_file() and direct.stat().st_size > 0:
        return direct.resolve()

    matches = [p for p in root.rglob(CHECKPOINT_NAME) if p.is_file() and p.stat().st_size > 0]
    if not matches:
        raise FileNotFoundError(
            f"Could not find {CHECKPOINT_NAME} under {root}. "
            "Check the ModelScope model ID/revision and that the repository contains the official SAM 3 checkpoint."
        )
    return sorted(matches, key=lambda p: (len(p.parts), str(p)))[0].resolve()


def download_sam3_checkpoint(
    model_id=DEFAULT_MODELSCOPE_ID,
    cache_dir=None,
    revision=None,
):
    """Download only sam3.pt from ModelScope and return its absolute path."""
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "ModelScope SDK is missing. Install it with: pip install modelscope"
        ) from exc

    kwargs = {"model_id": model_id, "allow_patterns": [CHECKPOINT_NAME]}
    if cache_dir:
        kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
    if revision:
        kwargs["revision"] = revision

    try:
        snapshot_dir = snapshot_download(**kwargs)
    except TypeError:
        # Compatibility with older ModelScope SDK releases.
        kwargs.pop("allow_patterns", None)
        kwargs["allow_file_pattern"] = [CHECKPOINT_NAME]
        snapshot_dir = snapshot_download(**kwargs)

    return find_checkpoint(snapshot_dir)

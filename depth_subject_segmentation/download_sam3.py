"""Download the official SAM 3 checkpoint from ModelScope."""
import argparse
from sam3_modelscope import DEFAULT_MODELSCOPE_ID, download_sam3_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODELSCOPE_ID)
    parser.add_argument("--cache-dir", help="Optional ModelScope cache directory")
    parser.add_argument("--revision", help="Optional ModelScope branch/tag/commit")
    args = parser.parse_args()

    checkpoint = download_sam3_checkpoint(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    print(f"SAM 3 checkpoint is ready: {checkpoint}")


if __name__ == "__main__":
    main()

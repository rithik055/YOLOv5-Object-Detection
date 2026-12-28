
# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""
Run YOLOv5 detection benchmarks on supported export formats.
Detection-only version without segmentation dependencies.
"""

import argparse
import platform
import sys
import time
from pathlib import Path

import pandas as pd

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import export
from models.experimental import attempt_load
from utils import notebook_init
from utils.general import LOGGER, check_yaml, file_size, print_args
from utils.torch_utils import select_device
from val import run as val_det


def run(
    weights=ROOT / "yolov5s.pt",
    imgsz=640,
    batch_size=1,
    data=ROOT / "data/coco128.yaml",
    device="",
    half=False,
    test=False,
    pt_only=False,
    hard_fail=False,
):
    """Run detection benchmarks on supported export formats."""

    results = []
    start_time = time.time()
    device = select_device(device)

    # Load detection model
    attempt_load(weights, fuse=False)

    for i, (name, fmt, suffix, cpu, gpu) in export.export_formats().iterrows():
        try:
            assert i not in (9, 10), "Inference not supported"

            assert i != 5 or platform.system() == "Darwin", (
                "CoreML inference only supported on macOS"
            )

            if "cpu" in device.type:
                assert cpu, "Inference not supported on CPU"

            if "cuda" in device.type:
                assert gpu, "Inference not supported on GPU"

            # Export
            if fmt == "-":
                exported_weights = weights
            else:
                exported_weights = export.run(
                    weights=weights,
                    imgsz=[imgsz],
                    include=[fmt],
                    batch_size=batch_size,
                    device=device,
                    half=half,
                )[-1]

            assert suffix in str(exported_weights), "Export failed"

            # Validate DetectionModel
            validation = val_det(
                data,
                exported_weights,
                batch_size,
                imgsz,
                plots=False,
                device=device,
                task="speed",
                half=half,
            )

            metric = validation[0][3]
            inference_time = validation[2][1]

            results.append([
                name,
                round(file_size(exported_weights), 1),
                round(metric, 4),
                round(inference_time, 2),
            ])

        except Exception as error:

            if hard_fail:
                raise RuntimeError(
                    f"Benchmark failed for {name}: {error}"
                ) from error

            LOGGER.warning(
                f"WARNING ⚠️ Benchmark failure for {name}: {error}"
            )

            results.append([name, None, None, None])

        if pt_only and i == 0:
            break

    # Print results
    LOGGER.info("\n")
    notebook_init()

    columns = [
        "Format",
        "Size (MB)",
        "mAP50-95",
        "Inference time (ms)",
    ]

    dataframe = pd.DataFrame(results, columns=columns)

    LOGGER.info(
        f"\nBenchmarks complete ({time.time() - start_time:.2f}s)"
    )

    LOGGER.info(str(dataframe))

    if hard_fail and isinstance(hard_fail, str):
        metrics = dataframe["mAP50-95"].dropna()
        floor = float(hard_fail)

        assert (metrics > floor).all(), (
            f"HARD FAIL: mAP50-95 < floor {floor}"
        )

    return dataframe


def test(
    weights=ROOT / "yolov5s.pt",
    imgsz=640,
    batch_size=1,
    data=ROOT / "data/coco128.yaml",
    device="",
    half=False,
    test=False,
    pt_only=False,
    hard_fail=False,
):
    """Test exporting a detection model."""

    results = []
    start_time = time.time()
    device = select_device(device)

    for name, fmt, suffix, gpu in export.export_formats().itertuples(
        index=False, name=None
    ):

        try:
            exported_weights = (
                weights
                if fmt == "-"
                else export.run(
                    weights=weights,
                    imgsz=[imgsz],
                    include=[fmt],
                    device=device,
                    half=half,
                )[-1]
            )

            assert suffix in str(exported_weights), "Export failed"

            results.append([name, True])

        except Exception as error:

            if hard_fail:
                raise RuntimeError(
                    f"Export test failed for {name}: {error}"
                ) from error

            LOGGER.warning(
                f"WARNING ⚠️ Export test failed for {name}: {error}"
            )

            results.append([name, False])

    LOGGER.info("\n")
    notebook_init()

    dataframe = pd.DataFrame(
        results,
        columns=["Format", "Export"]
    )

    LOGGER.info(
        f"\nExports complete ({time.time() - start_time:.2f}s)"
    )

    LOGGER.info(str(dataframe))

    return dataframe


def parse_opt():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        type=str,
        default=ROOT / "yolov5s.pt",
        help="weights path",
    )

    parser.add_argument(
        "--imgsz",
        "--img",
        "--img-size",
        type=int,
        default=640,
        help="inference size (pixels)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="batch size",
    )

    parser.add_argument(
        "--data",
        type=str,
        default=ROOT / "data/coco128.yaml",
        help="dataset.yaml path",
    )

    parser.add_argument(
        "--device",
        default="",
        help="cuda device",
    )

    parser.add_argument(
        "--half",
        action="store_true",
        help="use FP16 half precision",
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="test exports only",
    )

    parser.add_argument(
        "--pt-only",
        action="store_true",
        help="test PyTorch only",
    )

    parser.add_argument(
        "--hard-fail",
        nargs="?",
        const=True,
        default=False,
        help="raise on benchmark failure",
    )

    opt = parser.parse_args()

    opt.data = check_yaml(opt.data)

    print_args(vars(opt))

    return opt


def main(opt):
    """Run export tests or detection benchmarks."""

    if opt.test:
        test(**vars(opt))
    else:
        run(**vars(opt))


if __name__ == "__main__":

    opt = parse_opt()

    main(opt)

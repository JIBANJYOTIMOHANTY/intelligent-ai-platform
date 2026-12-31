
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from transformer_nlp.predictor import DistilBertPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "transformer"
    / "inference_benchmark.json"
)

SAMPLE_TEXT = (
    "The technology company announced a new artificial intelligence "
    "platform designed to improve business productivity and data analysis."
)

BATCH_SIZES = [1, 8, 16, 24]
WARMUP_RUNS = 5
BENCHMARK_RUNS = 30


def synchronize(device: str) -> None:
    """Wait for asynchronous accelerator operations to finish."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = math.ceil((percent / 100) * len(ordered)) - 1
    return ordered[max(0, index)]


def summarize_latency(latencies: list[float], batch_size: int = 1) -> dict:
    median_latency = statistics.median(latencies)

    return {
        "runs": len(latencies),
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": median_latency,
        "p95_latency_ms": percentile(latencies, 95),
        "throughput_articles_per_second": (
            batch_size / (median_latency / 1000)
        ),
    }


def benchmark_device(device: str) -> dict:
    print(f"\n{'=' * 60}")
    print(f"Benchmarking device: {device.upper()}")
    print(f"{'=' * 60}")

    # Measure model and tokenizer loading separately.
    load_start = time.perf_counter()

    predictor = DistilBertPredictor(device=device)
    predictor.load()

    synchronize(device)
    load_time = time.perf_counter() - load_start

    print(f"Model loading time: {load_time:.2f} seconds")

    results = {
        "device": device,
        "model_loading_time_seconds": load_time,
        "single_prediction": {},
        "batch_predictions": {},
    }

    # Warm up before measuring latency.
    print("\nWarming up model...")
    for _ in range(WARMUP_RUNS):
        predictor.predict(SAMPLE_TEXT)

    synchronize(device)
    print("Warm-up completed.")

    # Single-article inference.
    print("\nBenchmarking single predictions...")

    latencies = []

    for _ in range(BENCHMARK_RUNS):
        synchronize(device)
        start = time.perf_counter()

        predictor.predict(SAMPLE_TEXT)

        synchronize(device)
        latencies.append((time.perf_counter() - start) * 1000)

    results["single_prediction"] = summarize_latency(latencies)

    # Batch inference.
    print("\nBenchmarking batch predictions...")

    for batch_size in BATCH_SIZES:
        texts = [SAMPLE_TEXT] * batch_size

        # Warm up each batch size.
        for _ in range(WARMUP_RUNS):
            predictor.predict_batch(texts)

        synchronize(device)

        latencies = []

        for _ in range(BENCHMARK_RUNS):
            synchronize(device)
            start = time.perf_counter()

            predictor.predict_batch(texts)

            synchronize(device)
            latencies.append((time.perf_counter() - start) * 1000)

        results["batch_predictions"][str(batch_size)] = (
            summarize_latency(latencies, batch_size)
        )

        print(
            f"Batch {batch_size:2d}: "
            f"median={statistics.median(latencies):.2f} ms, "
            f"p95={percentile(latencies, 95):.2f} ms"
        )

    print(
        "\nSingle prediction median: "
        f"{results['single_prediction']['median_latency_ms']:.2f} ms"
    )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark DistilBERT inference performance."
    )

    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["mps", "cpu", "cuda"],
        default=["mps"],
        help="Devices to benchmark.",
    )

    args = parser.parse_args()

    all_results = {}

    for device in args.devices:
        if device == "mps" and not torch.backends.mps.is_available():
            print("Skipping MPS: not available.")
            continue

        if device == "cuda" and not torch.cuda.is_available():
            print("Skipping CUDA: not available.")
            continue

        all_results[device] = benchmark_device(device)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nBenchmark completed.")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

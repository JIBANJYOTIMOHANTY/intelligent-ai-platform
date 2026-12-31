
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "transformer"


def load_benchmark(device: str) -> dict:
    path = ARTIFACT_DIR / f"inference_benchmark_{device}.json"

    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if device not in data:
        raise ValueError(f"Expected '{device}' data in {path}")

    return data[device]


def build_comparison(cpu: dict, mps: dict) -> dict:
    rows = []

    # Model loading
    rows.append({
        "metric": "model_loading",
        "batch_size": None,
        "cpu_median_ms": cpu["model_loading_time_seconds"] * 1000,
        "mps_median_ms": mps["model_loading_time_seconds"] * 1000,
    })

    # Single prediction
    rows.append({
        "metric": "single_prediction",
        "batch_size": 1,
        "cpu_median_ms": cpu["single_prediction"]["median_latency_ms"],
        "mps_median_ms": mps["single_prediction"]["median_latency_ms"],
        "cpu_p95_ms": cpu["single_prediction"]["p95_latency_ms"],
        "mps_p95_ms": mps["single_prediction"]["p95_latency_ms"],
        "cpu_throughput": cpu["single_prediction"]["throughput_articles_per_second"],
        "mps_throughput": mps["single_prediction"]["throughput_articles_per_second"],
    })

    # Batch predictions
    for batch_size in sorted(
        cpu["batch_predictions"],
        key=int
    ):
        cpu_result = cpu["batch_predictions"][batch_size]
        mps_result = mps["batch_predictions"][batch_size]

        rows.append({
            "metric": "batch_prediction",
            "batch_size": int(batch_size),
            "cpu_median_ms": cpu_result["median_latency_ms"],
            "mps_median_ms": mps_result["median_latency_ms"],
            "cpu_p95_ms": cpu_result["p95_latency_ms"],
            "mps_p95_ms": mps_result["p95_latency_ms"],
            "cpu_throughput": cpu_result["throughput_articles_per_second"],
            "mps_throughput": mps_result["throughput_articles_per_second"],
        })

    for row in rows:
        cpu_latency = row["cpu_median_ms"]
        mps_latency = row["mps_median_ms"]

        row["mps_speedup"] = (
            cpu_latency / mps_latency if mps_latency else None
        )

        if row.get("cpu_throughput") and row.get("mps_throughput"):
            row["throughput_improvement_percent"] = (
                (row["mps_throughput"] / row["cpu_throughput"] - 1) * 100
            )

    return {
        "benchmark_runs_per_measurement": 30,
        "devices": ["cpu", "mps"],
        "comparison": rows,
    }


def save_json(data: dict) -> None:
    output = ARTIFACT_DIR / "inference_device_comparison.json"

    with output.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print(f"Saved: {output}")


def save_csv(data: dict) -> None:
    output = ARTIFACT_DIR / "inference_device_comparison.csv"
    rows = data["comparison"]

    fieldnames = sorted({
        key
        for row in rows
        for key in row
    })

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output}")


def print_summary(data: dict) -> None:
    print("\n" + "=" * 85)
    print("DISTILBERT CPU VS MPS INFERENCE COMPARISON")
    print("=" * 85)

    print(
        f"{'Metric':<22}"
        f"{'CPU Median':>15}"
        f"{'MPS Median':>15}"
        f"{'MPS Speedup':>16}"
        f"{'MPS Throughput':>17}"
    )

    for row in data["comparison"]:
        metric = row["metric"]

        if metric == "model_loading":
            label = "Model loading"
            cpu = f"{row['cpu_median_ms'] / 1000:.2f} s"
            mps = f"{row['mps_median_ms'] / 1000:.2f} s"
            speedup = "-"
            throughput = "-"
        else:
            label = (
                "Single prediction"
                if metric == "single_prediction"
                else f"Batch {row['batch_size']}"
            )
            cpu = f"{row['cpu_median_ms']:.2f} ms"
            mps = f"{row['mps_median_ms']:.2f} ms"
            speedup = f"{row['mps_speedup']:.2f}x"
            throughput = (
                f"{row['mps_throughput']:.2f}/sec"
            )

        print(
            f"{label:<22}"
            f"{cpu:>15}"
            f"{mps:>15}"
            f"{speedup:>16}"
            f"{throughput:>17}"
        )

    print("=" * 85)


def main():
    print("Loading CPU benchmark...")
    cpu = load_benchmark("cpu")

    print("Loading MPS benchmark...")
    mps = load_benchmark("mps")

    comparison = build_comparison(cpu, mps)

    save_json(comparison)
    save_csv(comparison)
    print_summary(comparison)

    print("\nDevice comparison completed successfully.")


if __name__ == "__main__":
    main()

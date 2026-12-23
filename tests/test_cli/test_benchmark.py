"""Tests for the mathviz benchmark CLI command."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from mathviz.cli import app

runner = CliRunner()

# Use two lightweight generators — enough to test multi-generator behavior
FAST_GENERATORS = "lorenz,torus"


@dataclass
class BenchmarkResult:
    """Holds shared benchmark run output."""

    result: Result
    output_path: Path
    html_content: str


def _run_benchmark(
    tmp_path: Path,
    generators: str = FAST_GENERATORS,
    runs: str = "1",
    workers: str = "1",
) -> tuple[Result, Path]:
    """Run the benchmark command and return (result, output_path)."""
    output = tmp_path / "report.html"
    result = runner.invoke(
        app,
        [
            "benchmark",
            "--generators", generators,
            "--runs", runs,
            "--workers", workers,
            "--output", str(output),
        ],
    )
    return result, output


def _build_benchmark(
    tmp_path_factory: pytest.TempPathFactory,
    name: str,
    **kwargs: str,
) -> BenchmarkResult:
    """Run the benchmark once and return its output as a BenchmarkResult."""
    tmp_path = tmp_path_factory.mktemp(name)
    result, output = _run_benchmark(tmp_path, **kwargs)
    html_content = output.read_text(encoding="utf-8") if output.exists() else ""
    return BenchmarkResult(result=result, output_path=output, html_content=html_content)


@pytest.fixture(scope="class")
def shared_benchmark(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkResult:
    """Run the default benchmark once and share the result across TestBenchmarkCommand tests."""
    return _build_benchmark(tmp_path_factory, "benchmark")


class TestBenchmarkCommand:
    """`benchmark` on lorenz and torus exits 0, writes the HTML report and prints a summary."""

    def test_benchmark_runs_without_error(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """mathviz benchmark runs without error on at least 2 generators."""
        assert shared_benchmark.result.exit_code == 0, (
            f"Exit code {shared_benchmark.result.exit_code}: "
            f"{shared_benchmark.result.output}"
        )

    def test_html_file_created_with_table(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """The benchmark creates an HTML file containing a <table> element."""
        assert shared_benchmark.result.exit_code == 0
        assert shared_benchmark.output_path.exists()
        assert "<table" in shared_benchmark.html_content

    def test_generator_rows_have_timing_columns(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """The report names both generators, the four stages Generate to Validate, and Total."""
        assert shared_benchmark.result.exit_code == 0
        for name in FAST_GENERATORS.split(","):
            assert name in shared_benchmark.html_content
        for stage in ["Generate", "Represent", "Transform", "Validate", "Total"]:
            assert stage in shared_benchmark.html_content

    def test_report_contains_exactly_requested_generators(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """The report names both requested generators and contains at least 3 <tr> tags."""
        assert shared_benchmark.result.exit_code == 0
        html = shared_benchmark.html_content
        for name in FAST_GENERATORS.split(","):
            assert name in html
        # Header + one data row per generator
        generator_count = len(FAST_GENERATORS.split(","))
        assert html.count("<tr>") >= generator_count + 1

    def test_single_run_produces_results(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """The default single-run benchmark report includes the run count."""
        assert shared_benchmark.result.exit_code == 0
        assert "torus" in shared_benchmark.html_content
        assert "Runs: 1" in shared_benchmark.html_content

    def test_text_summary_printed_to_stdout(
        self, shared_benchmark: BenchmarkResult,
    ) -> None:
        """The benchmark prints a text summary to stdout."""
        assert shared_benchmark.result.exit_code == 0
        assert "Benchmark" in shared_benchmark.result.output
        assert "torus" in shared_benchmark.result.output


@pytest.fixture(scope="class")
def error_benchmark(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkResult:
    """Run a benchmark with one valid and one invalid generator."""
    return _build_benchmark(
        tmp_path_factory, "benchmark_error",
        generators="torus,nonexistent_generator_xyz",
    )


class TestBenchmarkErrorHandling:
    """Test error handling and generator filtering in the benchmark command."""

    def test_failed_generator_in_report_not_crash(
        self, error_benchmark: BenchmarkResult,
    ) -> None:
        """With one unknown generator the run exits 0; the report names both."""
        assert error_benchmark.result.exit_code == 0
        assert "nonexistent_generator_xyz" in error_benchmark.html_content
        assert "torus" in error_benchmark.html_content

    def test_generators_flag_excludes_unrequested(
        self, error_benchmark: BenchmarkResult,
    ) -> None:
        """The --generators flag excludes generators outside the list."""
        assert error_benchmark.result.exit_code == 0
        # The request lists only torus and nonexistent_generator_xyz.
        # The report must exclude lorenz to show that --generators filters the results.
        assert "lorenz" not in error_benchmark.html_content


class TestBenchmarkTimings:
    """Test timing accuracy in benchmark results."""

    def test_stage_timings_sum_to_total(self) -> None:
        """Per-stage timings sum to between 50% and 110% of the total time."""
        from mathviz.cli_benchmark import _run_single_generator

        result = _run_single_generator("torus", 1)
        assert result.error is None

        stage_sum = sum(result.stage_timings.values())
        assert stage_sum <= result.total_time * 1.1, (
            f"Stage sum {stage_sum:.4f} exceeds "
            f"total {result.total_time:.4f} by >10%"
        )
        assert stage_sum >= result.total_time * 0.5, (
            f"Stage sum {stage_sum:.4f} is less than "
            f"50% of total {result.total_time:.4f}"
        )

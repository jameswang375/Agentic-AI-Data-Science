#!/usr/bin/env python
import warnings
from data_science_crew.crew import DataScienceCrew, STEPS
from data_science_crew import progress

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information

def run(*, dataset_path: str, run_dir: str = ".", emit=None):
    """
    Run the full CrewAI data science pipeline for a dataset.
    All outputs are scoped to run_dir for per-run isolation.
    If emit is provided, progress events are pushed to it as the pipeline runs.
    """
    from pathlib import Path

    run_path = Path(run_dir)
    cleaned_dataset_path = str(run_path / "data" / "cleaned.csv")
    plots_dir = str(run_path / "reports" / "plots")
    report_path = run_path / "reports" / "insights_report.md"

    (run_path / "data").mkdir(parents=True, exist_ok=True)
    (run_path / "reports").mkdir(parents=True, exist_ok=True)

    if emit:
        progress.setup(emit)
        progress.emit({"type": "task_started", "task": STEPS[0], "index": 0})

    try:
        result = DataScienceCrew().crew().kickoff(
            inputs={
                "dataset_path": dataset_path,
                "cleaned_dataset_path": cleaned_dataset_path,
                "plots_dir": plots_dir,
            }
        )
        report_path.write_text(result.raw)
    finally:
        progress.teardown()
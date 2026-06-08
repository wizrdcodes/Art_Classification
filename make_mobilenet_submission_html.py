import base64
import csv
import html
import json
from pathlib import Path
from datetime import datetime


RUNS_DIR = Path("runs")
RUN_TAG = "mobilenet_v3_small_transfer"
SOURCE_CODE_PATH = Path("Art_Classification_MobileNet.py")

OPTIONAL_OUTPUT_FILENAMES = [
    "mobilenet_run_output.txt",
    "mobilenet_run_output",
]


def read_text(path: Path, default: str = "") -> str:
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    return default


def read_json(path: Path, default=None):
    if default is None:
        default = {}

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    return default


def image_to_base64_data_uri(image_path: Path) -> str:
    suffix = image_path.suffix.lower().replace(".", "")

    if suffix == "jpg":
        suffix = "jpeg"

    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:image/{suffix};base64,{encoded}"


def find_latest_run_dir(runs_dir: Path, run_tag: str) -> Path:
    if not runs_dir.exists():
        raise FileNotFoundError(f"Could not find runs folder: {runs_dir}")

    matching_dirs = [
        path for path in runs_dir.iterdir()
        if path.is_dir()
        and run_tag in path.name
        and (path / "run_summary.json").exists()
    ]

    if not matching_dirs:
        raise FileNotFoundError(
            f"No completed run folder found for tag '{run_tag}'. "
            f"Expected something like runs/YYYYMMDD_HHMMSS_{run_tag}/run_summary.json"
        )

    return max(matching_dirs, key=lambda path: path.stat().st_mtime)


def find_console_output(run_dir: Path) -> str:
    for filename in OPTIONAL_OUTPUT_FILENAMES:
        run_output_path = run_dir / filename
        root_output_path = Path(filename)

        if run_output_path.exists():
            return read_text(run_output_path)

        if root_output_path.exists():
            return read_text(root_output_path)

    return ""


def format_percent(value, digits=3) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_float(value, digits=4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def get_latest_experiment_log_row(experiment_log_path: Path, run_name: str):
    if not experiment_log_path.exists():
        return None

    with open(experiment_log_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    matching_rows = [row for row in rows if row.get("run_name") == run_name]

    if matching_rows:
        return matching_rows[-1]

    return rows[-1] if rows else None


def make_reconstructed_output(config: dict, summary: dict, report_text: str) -> str:
    lines = []

    lines.append("Reconstructed output from saved run files")
    lines.append("=" * 48)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(f"device = {config.get('device', 'N/A')}")
    lines.append(f"RUN_NAME = {config.get('run_name', 'N/A')}")
    lines.append(f"RUN_TAG = {config.get('run_tag', 'N/A')}")
    lines.append(f"Dataset directory: {config.get('dataset_dir', 'N/A')}")
    lines.append("")
    lines.append(f"Number of classes: {len(config.get('classes', []))}")
    lines.append(f"Classes: {config.get('classes', 'N/A')}")
    lines.append(f"Training data size: {config.get('train_size', 'N/A')}")
    lines.append(f"Validation data size: {config.get('val_size', 'N/A')}")
    lines.append(f"Test data size: {config.get('test_size', 'N/A')}")
    lines.append(f"Batch size: {config.get('batch_size', 'N/A')}")
    lines.append(f"Epochs: {config.get('num_epoch', 'N/A')}")
    lines.append("")

    train_loss = summary.get("train_loss", [])
    train_acc = summary.get("train_accuracy", [])
    val_loss = summary.get("val_loss", [])
    val_acc = summary.get("val_accuracy", [])

    lines.append("Epoch results")
    lines.append("-" * 48)

    total_epochs = max(len(train_loss), len(train_acc), len(val_loss), len(val_acc))

    for index in range(total_epochs):
        epoch_num = index + 1

        tl = train_loss[index] if index < len(train_loss) else None
        ta = train_acc[index] if index < len(train_acc) else None
        vl = val_loss[index] if index < len(val_loss) else None
        va = val_acc[index] if index < len(val_acc) else None

        lines.append(
            f"Epoch {epoch_num}: "
            f"train loss = {format_float(tl)}, "
            f"train accuracy = {format_percent(ta)}, "
            f"validation loss = {format_float(vl)}, "
            f"validation accuracy = {format_percent(va)}"
        )

    lines.append("")
    lines.append(f"Best validation accuracy: {format_percent(summary.get('best_val_accuracy'))}")
    lines.append(f"Best epoch: {summary.get('best_epoch', 'N/A')}")
    lines.append(f"Runtime: {format_float(summary.get('time_spent_min'), digits=2)} minutes")
    lines.append(f"Checkpoint path: {summary.get('checkpoint_path', 'N/A')}")
    lines.append("")

    if report_text.strip():
        lines.append("Classification report")
        lines.append("-" * 48)
        lines.append(report_text.strip())

    return "\n".join(lines)


def make_json_pretty(data) -> str:
    return json.dumps(data, indent=4, ensure_ascii=False)


def make_key_results_table(summary: dict, log_row: dict | None) -> str:
    test_acc = "N/A"
    test_loss = "N/A"

    if log_row:
        test_acc = format_percent(log_row.get("test_acc"))
        test_loss = format_float(log_row.get("test_loss"))

    rows = [
        ("Best validation accuracy", format_percent(summary.get("best_val_accuracy"))),
        ("Best epoch", summary.get("best_epoch", "N/A")),
        ("Test accuracy", test_acc),
        ("Test loss", test_loss),
        ("Runtime", f"{format_float(summary.get('time_spent_min'), digits=2)} minutes"),
    ]

    row_html = "\n".join(
        f"<tr><th>{html.escape(str(label))}</th><td>{html.escape(str(value))}</td></tr>"
        for label, value in rows
    )

    return f"""
<table>
    <tbody>
        {row_html}
    </tbody>
</table>
"""


def make_plot_section(plots_dir: Path) -> str:
    if not plots_dir.exists():
        return "<p>No plots folder found.</p>"

    image_paths = sorted(
        list(plots_dir.glob("*.png"))
        + list(plots_dir.glob("*.jpg"))
        + list(plots_dir.glob("*.jpeg"))
    )

    if not image_paths:
        return "<p>No plot images found.</p>"

    sections = []

    for image_path in image_paths:
        data_uri = image_to_base64_data_uri(image_path)
        sections.append(f"""
<h3>{html.escape(image_path.name)}</h3>
<img src="{data_uri}" alt="{html.escape(image_path.name)}">
""")

    return "\n".join(sections)


def build_html(
    run_dir: Path,
    source_code: str,
    config: dict,
    summary: dict,
    report_text: str,
    terminal_output: str,
    experiment_log_row: dict | None,
) -> str:
    run_name = run_dir.name
    root_plots_dir = Path("mobilenet_plots")
    run_plots_dir = run_dir / "mobilenet_plots"

    if root_plots_dir.exists():
        plots_dir = root_plots_dir
    elif run_plots_dir.exists():
        plots_dir = run_plots_dir
    else:
        plots_dir = run_dir / "plots"

    if not terminal_output.strip():
        terminal_output = make_reconstructed_output(config, summary, report_text)

    experiment_log_text = (
        make_json_pretty(experiment_log_row)
        if experiment_log_row
        else "No experiment log row found."
    )

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>MobileNetV3 Small Art Classification Evidence</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            line-height: 1.5;
            color: #222;
            background: #ffffff;
        }}

        h1, h2, h3 {{
            color: #1f3a5f;
        }}

        .summary {{
            background: #eef5ff;
            padding: 16px;
            border-radius: 8px;
            border-left: 5px solid #1f3a5f;
            margin-bottom: 24px;
        }}

        table {{
            border-collapse: collapse;
            margin-top: 12px;
            margin-bottom: 24px;
            width: 100%;
            max-width: 800px;
        }}

        th, td {{
            border: 1px solid #ddd;
            padding: 10px;
            text-align: left;
        }}

        th {{
            background: #f4f4f4;
            width: 280px;
        }}

        pre {{
            background: #f4f4f4;
            padding: 16px;
            overflow-x: auto;
            border-radius: 8px;
            font-size: 13px;
            white-space: pre-wrap;
        }}

        img {{
            max-width: 900px;
            width: 100%;
            border: 1px solid #ddd;
            border-radius: 8px;
            margin-bottom: 24px;
        }}

        .small-note {{
            color: #555;
            font-size: 14px;
        }}
    </style>
</head>
<body>

<h1>AI vs Non-AI Art Classification: MobileNetV3 Small</h1>

<div class="summary">
    <p><strong>Run:</strong> {html.escape(str(run_name))}</p>
    <p><strong>Model:</strong> Pretrained MobileNetV3 Small with transfer learning.</p>
    <p><strong>Dataset:</strong> {html.escape(str(config.get("train_size", "N/A")))} training, {html.escape(str(config.get("val_size", "N/A")))} validation, {html.escape(str(config.get("test_size", "N/A")))} testing images.</p>
    <p><strong>Classes:</strong> {html.escape(str(config.get("classes", "N/A")))}</p>
    <p><strong>Training strategy:</strong> {html.escape(str(config.get("trainable_strategy", "classifier head + final feature block")))}</p>
</div>

<h2>Key Results</h2>
{make_key_results_table(summary, experiment_log_row)}

<h2>Plots</h2>
{make_plot_section(plots_dir)}

<h2>Run Summary JSON</h2>
<pre>{html.escape(make_json_pretty(summary))}</pre>

<h2>Configuration JSON</h2>
<pre>{html.escape(make_json_pretty(config))}</pre>

<h2>Classification Report</h2>
<pre>{html.escape(report_text)}</pre>

<h2>Experiment Log Row</h2>
<pre>{html.escape(experiment_log_text)}</pre>

<h2>Terminal Output</h2>
<p class="small-note">
If exact console output was not saved to a text file, this section is reconstructed from the saved run files.
</p>
<pre>{html.escape(terminal_output)}</pre>

<h2>Relevant Code</h2>
<pre>{html.escape(source_code)}</pre>

</body>
</html>
"""

    return html_content


def main():
    run_dir = find_latest_run_dir(RUNS_DIR, RUN_TAG)

    config_path = run_dir / "config.json"
    summary_path = run_dir / "run_summary.json"
    report_path = run_dir / "mobilenet_classification_report.txt"
    experiment_log_path = RUNS_DIR / "experiment_log.csv"

    config = read_json(config_path)
    summary = read_json(summary_path)
    report_text = read_text(report_path, default="No classification report found.")
    source_code = read_text(SOURCE_CODE_PATH, default="Source code file not found.")
    terminal_output = find_console_output(run_dir)

    run_name = config.get("run_name", run_dir.name)
    experiment_log_row = get_latest_experiment_log_row(experiment_log_path, run_name)

    html_content = build_html(
        run_dir=run_dir,
        source_code=source_code,
        config=config,
        summary=summary,
        report_text=report_text,
        terminal_output=terminal_output,
        experiment_log_row=experiment_log_row,
    )

    output_path = run_dir / f"{run_name}_Art_Classification_MobileNet_Submission.html"
    output_path.write_text(html_content, encoding="utf-8")

    root_copy_path = Path(f"{run_name}_Art_Classification_MobileNet_Submission.html")
    root_copy_path.write_text(html_content, encoding="utf-8")

    print("HTML submission file created:")
    print(output_path)
    print()
    print("Root copy also created:")
    print(root_copy_path)


if __name__ == "__main__":
    main()


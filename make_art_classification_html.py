from pathlib import Path
import html
import base64
import json

PROJECT_DIR = Path("/Users/wizrdm/PycharmProjects/Art_Classification")
CODE_FILE = PROJECT_DIR / "Art_Classification.py"
RUNS_DIR = PROJECT_DIR / "runs"

RUN_DIR = RUNS_DIR / "20260422_185453_pretrained_transfer"

OUTPUT_TEXT_FILE = RUN_DIR / "run_output.txt"
HTML_OUTPUT = PROJECT_DIR / f"{RUN_DIR.name}_Art_Classification_Submission.html"

PLOTS = [
    ("Sample Original Image", RUN_DIR / "plots" / "sample_original.png"),
    ("Augmented Sample: Rotation + Crop 1", RUN_DIR / "plots" / "sample_augmented_rotation_1.png"),
    ("Augmented Sample: Rotation + Crop 2", RUN_DIR / "plots" / "sample_augmented_rotation_2.png"),
    ("Augmented Sample: Perspective + Crop 1", RUN_DIR / "plots" / "sample_augmented_perspective_1.png"),
    ("Augmented Sample: Perspective + Crop 2", RUN_DIR / "plots" / "sample_augmented_perspective_2.png"),
    ("Random Dataset Sample Grid", RUN_DIR / "plots" / "random_sample_grid.png"),
    ("Patchified Sample Image", RUN_DIR / "plots" / "sample_patch_grid.png"),
    ("Loss Curve", RUN_DIR / "plots" / "loss_curve.png"),
    ("Accuracy Curve", RUN_DIR / "plots" / "accuracy_curve.png"),
    ("Confusion Matrix", RUN_DIR / "plots" / "confusion_matrix.png"),
]

def image_to_base64(path):
    if not path.exists():
        return f"<p><strong>Missing:</strong> {path}</p>"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f'<img src="data:image/png;base64,{encoded}" alt="{path.name}">'

def read_text(path):
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    return f"Missing file: {path}"

code_text = read_text(CODE_FILE)
output_text = read_text(OUTPUT_TEXT_FILE)

summary_path = RUN_DIR / "run_summary.json"
classification_report_path = RUN_DIR / "classification_report.txt"

summary_text = read_text(summary_path)
classification_report_text = read_text(classification_report_path)

plot_html = "\n".join(
    f"<h3>{title}</h3>{image_to_base64(path)}"
    for title, path in PLOTS
)

html_text = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Art Classification Coursework Evidence</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            line-height: 1.5;
            color: #222;
        }}
        h1, h2, h3 {{
            color: #1f3a5f;
        }}
        pre {{
            background: #f4f4f4;
            padding: 16px;
            overflow-x: auto;
            border-radius: 8px;
            font-size: 13px;
        }}
        img {{
            max-width: 900px;
            width: 100%;
            border: 1px solid #ddd;
            border-radius: 8px;
            margin-bottom: 24px;
        }}
        .summary {{
            background: #eef5ff;
            padding: 16px;
            border-radius: 8px;
            border-left: 5px solid #1f3a5f;
        }}
    </style>
</head>
<body>

<h1>AI vs Non-AI Art Classification</h1>

<div class="summary">
    <p><strong>Model:</strong> Pretrained Vision Transformer ViT-B/16 with partial fine-tuning.</p>
    <p><strong>Dataset:</strong> 18,618 images across 2 classes: AI Generated and Non AI Generated.</p>
    <p><strong>Split:</strong> 13,033 training, 2,793 validation, 2,792 testing.</p>
    <p><strong>Best Validation Accuracy:</strong> 93.91% at epoch 6.</p>
    <p><strong>Test Accuracy:</strong> 94.019%.</p>
</div>

<h2>Plots</h2>
{plot_html}

<h2>Run Summary JSON</h2>
<pre>{html.escape(summary_text)}</pre>

<h2>Classification Report</h2>
<pre>{html.escape(classification_report_text)}</pre>

<h2>Terminal Output</h2>
<pre>{html.escape(output_text)}</pre>

<h2>Relevant Code</h2>
<pre>{html.escape(code_text)}</pre>

</body>
</html>
"""

HTML_OUTPUT.write_text(html_text, encoding="utf-8")
print(f"Created HTML file: {HTML_OUTPUT}")
print(f"Using run folder: {RUN_DIR}")
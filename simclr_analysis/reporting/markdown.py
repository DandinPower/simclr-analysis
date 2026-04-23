from __future__ import annotations

from pathlib import Path

from simclr_analysis.utils import ensure_directory, write_text


def markdown_table(rows: list[dict[str, object]]) -> str:
    if not rows:
        return "_No rows available._"
    headers = list(rows[0].keys())
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_rows = []
    for row in rows:
        body_rows.append("| " + " | ".join(_format_cell(row.get(header)) for header in headers) + " |")
    return "\n".join([header_row, separator_row, *body_rows])


def _format_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_experiment_report(
    path: str | Path,
    *,
    title: str,
    objective: str,
    dependencies: tuple[str, ...],
    config_table: list[dict[str, object]],
    summary_table: list[dict[str, object]],
    comparison_table: list[dict[str, object]],
    figure_entries: list[dict[str, str]],
    discussion_prompts: list[str],
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    dependency_text = ", ".join(dependencies) if dependencies else "None"
    figure_lines = []
    for entry in figure_entries:
        figure_lines.append(
            f"- {entry['label']}: [{entry['caption']}]({entry['path']})"
        )
    discussion_lines = [f"- {prompt}" for prompt in discussion_prompts]
    content = "\n".join(
        [
            f"# {title}",
            "",
            "## Objective",
            objective,
            "",
            "## Dependency Context",
            dependency_text,
            "",
            "## Configuration Table",
            markdown_table(config_table),
            "",
            "## Result Summary Table",
            markdown_table(summary_table),
            "",
            "## Comparison Table",
            markdown_table(comparison_table),
            "",
            "## Figures",
            *(figure_lines or ["- No figures were generated."]),
            "",
            "## Manual Discussion Prompts",
            *(discussion_lines or ["- What message should the reader take from these metrics and plots?"]),
            "",
        ]
    )
    write_text(destination, content)
    return destination


def write_suite_report(
    path: str | Path,
    *,
    title: str,
    summary_table: list[dict[str, object]],
    figure_entries: list[dict[str, str]],
    experiment_links: list[dict[str, str]],
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    figure_lines = [f"- {entry['label']}: [{entry['caption']}]({entry['path']})" for entry in figure_entries]
    experiment_lines = [f"- [{entry['label']}]({entry['path']})" for entry in experiment_links]
    content = "\n".join(
        [
            f"# {title}",
            "",
            "## Experiment Index",
            *(experiment_lines or ["- No experiment reports were generated."]),
            "",
            "## Summary Table",
            markdown_table(summary_table),
            "",
            "## Figures",
            *(figure_lines or ["- No suite-level figures were generated."]),
            "",
        ]
    )
    write_text(destination, content)
    return destination

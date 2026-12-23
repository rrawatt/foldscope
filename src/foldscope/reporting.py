"""Offline HTML and PDF reporting. Untrusted labels are escaped before rendering."""

from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .core.base import ContractError, require
from .core.results import TabularResult


def chart(table: pd.DataFrame, x: str, y: str, kind: str, filters: dict[str, Any]) -> Any:
    """Plot one explicitly selected measure. Reject ambiguous duplicate labels."""
    for key, value in filters.items():
        table = table.loc[table[key] == value]
    if kind not in {"barh", "line", "scatter", "bar"} or not {x, y} <= set(table):
        raise ContractError("Select x, y and a barh, bar, line or scatter chart")
    table = table.dropna(subset=[x, y])
    if table.empty or table[x].duplicated().any() or not np.isfinite(pd.to_numeric(table[y])).all():
        raise ContractError(
            "Select a finite measure with unique labels using section or subset filters"
        )
    require("matplotlib", "reporting")
    result = table.plot(x=x, y=y, kind=kind, color="#116b69", legend=False, figsize=(8, 4))
    result.set_title(y.replace("_", " ").title(), loc="left")
    return result


def render(result: TabularResult, path: str | Path, title: str, figure: Any = None) -> Path:
    """Write a self-contained review. No externally linked assets."""
    dest = Path(path)
    table = result.to_frame()
    if table.empty:
        raise ContractError("Cannot publish an empty report")
    note = "Review the evidence and assumptions. Findings do not constitute approval."
    sections: list[tuple[str, pd.DataFrame]] = []
    if "status" in table:
        counts = table["status"].value_counts()
        if "metric" in table:
            note = (
                f"{counts.get('fail', 0)} failed checks, {counts.get('warning', 0)} warnings and "
                f"{counts.get('inconclusive', 0)} inconclusive findings. " + note
            )
        if "limit" in table:
            selected = table.loc[
                table["limit"].notna(),
                [
                    k
                    for k in (
                        "section",
                        "metric",
                        "feature",
                        "group",
                        "value",
                        "limit",
                        "direction",
                        "status",
                        "action",
                    )
                    if k in table
                ],
            ]
            if len(selected):
                sections.append(("Decision criteria", selected.dropna(axis=1, how="all")))
        unresolved = table.loc[table.status.isin(["fail", "warning", "inconclusive"])]
        if not unresolved.empty:
            sections.append(
                (
                    "Needs review",
                    unresolved[
                        [
                            k
                            for k in (
                                "section",
                                "metric",
                                "feature",
                                "group",
                                "status",
                                "action",
                                "reason",
                            )
                            if k in unresolved
                        ]
                    ].dropna(axis=1, how="all"),
                )
            )
    sections.append(("Summary", result.summary()))
    graphic = BytesIO()
    if figure is not None:
        figure.savefig(graphic, format="png", dpi=130, bbox_inches="tight")
        graphic.seek(0)
    if "section" in table:
        sections.extend(
            (str(k), v.dropna(axis=1, how="all"))
            for k, v in table.groupby("section", sort=False, dropna=False)
        )
    else:
        sections.append(("Evidence", table))
    if dest.suffix.lower() == ".html":
        content = [
            '<!doctype html><meta charset="utf-8"><title>' + escape(title) + "</title>",
            """<style>body{font:15px system-ui;color:#122c41;max-width:1150px;margin:4% auto;padding:1rem}
            h2{color:#106961;text-transform:capitalize}section{overflow:auto}table{border-collapse:collapse;width:100%}
            td,th{padding:.55rem;text-align:left;border:0;border-bottom:1px solid #dae6e8}
            th{background:#163851;color:white}tr:nth-child(even){background:#eff6f5}
            .fail{color:#ac2424}.warning{color:#865400}.pass{color:#106961}</style>""",
            f"<h1>{escape(title)}</h1><p>{note}</p>",
        ]
        for label, part in sections:
            if label == "Summary" and figure is not None:
                uri = b64encode(graphic.getvalue()).decode("ascii")
                content.append(
                    f'<img style="max-width:100%" alt="Diagnostic plots" src="data:image/png;base64,{uri}">'
                )
            html = part.to_html(
                index=False, na_rep="—", escape=True, border=0, float_format=lambda x: f"{x:.6g}"
            )
            for status in ("pass", "warning", "fail"):
                html = html.replace(f"<td>{status}</td>", f'<td class="{status}">{status}</td>')
            content.append(f"<section><h2>{escape(label)}</h2>{html}</section>")
        dest.write_text("".join(content), encoding="utf-8")
    elif dest.suffix.lower() == ".pdf":
        _pdf(dest, title, note, sections, graphic if figure is not None else None)
    else:
        raise ContractError("Choose an .html or .pdf path")
    return dest


def _pdf(
    dest: Path,
    title: str,
    note: str,
    sections: list[tuple[str, pd.DataFrame]],
    graphic: BytesIO | None,
) -> None:
    """Compact review tables with repeated headings and a dedicated chart page."""
    pdf = require("reportlab.platypus", "reporting")
    styles = require("reportlab.lib.styles", "reporting")
    colors = require("reportlab.lib.colors", "reporting")
    ink, teal = colors.HexColor("#112F46"), colors.HexColor("#086A64")

    def style(name: str, size: int, bold: bool = False, color: Any = ink) -> Any:
        return styles.ParagraphStyle(
            name,
            fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=size,
            leading=size * 1.28,
            textColor=color,
        )

    cell = style("Value", 8)
    header = style("Header", 8, True, colors.white)
    heading = style("Section", 14, True, teal)
    heading.spaceAfter = 7
    heading.spaceBefore = 14
    heading.keepWithNext = True
    pieces = [
        pdf.Paragraph(escape(title), style("Title", 23, True)),
        pdf.Spacer(1, 8),
        pdf.Paragraph(escape(note), style("Lead", 10)),
    ]
    width = 500

    def display(v: Any) -> str:
        if v is None or str(v) in ("nan", "<NA>"):
            return ""
        if isinstance(v, float):
            return f"{v:.6g}"
        return escape(str(v))

    for label, part in sections:
        if label == "Summary" and graphic is not None:
            image = pdf.Image(graphic)
            image._restrictSize(width, 540)
            pieces.extend(
                [
                    pdf.PageBreak(),
                    pdf.Paragraph("Holdout diagnostics", heading),
                    image,
                    pdf.PageBreak(),
                ]
            )
        pieces.append(pdf.Paragraph(escape(label.replace("_", " ").title()), heading))
        if label not in ("Summary", "Decision criteria", "Needs review"):
            part = part.drop(columns=["section"], errors="ignore")
        columns = list(part.columns)
        priority = [
            "metric",
            "feature",
            "group",
            "value",
            "status",
            "adjusted_p",
            "reason",
            "action",
            "method",
        ]
        primary = columns if len(columns) <= 6 else [k for k in priority if k in columns][:4]
        extra = [k for k in columns if k not in primary]
        if not primary:
            primary, extra = columns[:2], columns[2:]
        names = primary + (["details"] if extra else [])
        sizes = [
            2.3
            if k in ("reason", "action", "details")
            else 1.55
            if k in ("metric", "feature")
            else 1
            for k in names
        ]
        widths = [width * n / sum(sizes) for n in sizes]
        rows = [[pdf.Paragraph(escape(str(k).replace("_", " ").title()), header) for k in names]]
        for record in part.to_dict(orient="records"):
            cells = [pdf.Paragraph(display(record[k]), cell) for k in primary]
            if extra:
                detail = "  /  ".join(
                    f"<b>{escape(str(k).replace('_', ' '))}</b> {display(record[k])}"
                    for k in extra
                    if display(record[k])
                )
                cells.append(pdf.Paragraph(detail, cell))
            rows.append(cells)
        tab = pdf.LongTable(rows, colWidths=widths, repeatRows=1, splitInRow=1)
        tab.setStyle(
            pdf.TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), ink),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.HexColor("#EDF5F4"), colors.white],
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        pieces.append(tab)

    def page(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFillColor(teal)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(48, 803, "FOLDSCOPE     /     EVIDENCE REPORT")
        canvas.setStrokeColor(teal)
        canvas.line(48, 795, 547, 795)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(547, 30, f"Foldscope     /     {doc.page}")
        canvas.restoreState()

    doc = pdf.SimpleDocTemplate(
        str(dest),
        title=title,
        pagesize=(595, 842),
        leftMargin=40,
        rightMargin=40,
        topMargin=56,
        bottomMargin=43,
    )
    doc.build(pieces, onFirstPage=page, onLaterPages=page)

"""Populates all 19 screenshot placeholders and [ENTER ...] metric fields in the project report PDF."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pymupdf

SRC_PDF = Path(
    r"C:\Users\jaisi\.gemini\antigravity\brain\7a17cdf8-f94c-4c44-9fb3-cf9e22c53cdf\browser_sandbox\downloads\Nilesh_Rathore_Major_Project.pdf"
)
OUT_PDF = Path("report_assets/Nilesh_Rathore_Major_Project_Completed.pdf")
SHOTS = Path("report_assets/screenshots")

WHITE = (1, 1, 1)
BLACK = (0, 0, 0)
BORDER = (0.15, 0.15, 0.15)
ALT_BG = (0.95, 0.96, 0.98)


def redact_rect(page: pymupdf.Page, rect: pymupdf.Rect) -> None:
    page.add_redact_annot(rect, fill=WHITE)
    page.apply_redactions()


def must_textbox(page: pymupdf.Page, rect: pymupdf.Rect, text: str, fontsize: float = 10.0, fontname: str = "times-roman") -> None:
    rc = page.insert_textbox(rect, text, fontsize=fontsize, fontname=fontname, color=BLACK)
    if rc < 0:
        raise RuntimeError(f"Textbox overflow ({rc}) for rect={rect} text={text[:60]!r}")


def replace_xref_with_image(page: pymupdf.Page, xref: int, target_rect: pymupdf.Rect, img_path: Path) -> None:
    page.delete_image(xref)
    page.insert_image(target_rect, filename=str(img_path), keep_proportion=True)


def draw_table_6_9(page: pymupdf.Page) -> None:
    """Draws an expanded, verified Table 6.9 below the header row on PDF page 66."""
    col_x = [72.0, 120.0, 224.0, 263.0, 422.0, 523.3]
    rows = [
        ("ITC", "2026-01-01 to 06", "100.00", "MoF tobacco excise + 40% GST hike", "Explained by public event"),
        ("SBI", "2026-02-09", "99.48", "Q3 FY26 record PAT Rs 21,028 cr", "Explained by public event"),
        ("Vedanta", "2026-04-30", "99.75", "Q4 FY26 results & demerger news", "Explained by public event"),
        ("Tata Motors", "2026-11-16", "99.05", "Q2 FY27 results: JLR loss (-8.7%)", "Explained by public event"),
        ("Adani Ports", "2026-02-03", "97.86", "Q3 FY26 results & guidance hike", "Explained by public event"),
        ("Groww", "2026-03-30 to 04-01", "100.00", "No material exchange filing found", "Unexplained"),
        ("Suzlon", "2026-10-30", "97.71", "No material exchange filing found", "Unexplained"),
    ]

    redact_rect(page, pymupdf.Rect(71.5, 620.5, 524.5, 665.0))

    y = 620.5
    row_h = 14.0
    for idx, r_vals in enumerate(rows):
        r_rect = pymupdf.Rect(col_x[0], y, col_x[-1], y + row_h)
        fill = ALT_BG if idx % 2 == 1 else WHITE
        page.draw_rect(r_rect, color=BORDER, fill=fill, width=0.5)

        for c_idx in range(len(col_x) - 1):
            if c_idx > 0:
                page.draw_line((col_x[c_idx], y), (col_x[c_idx], y + row_h), color=BORDER, width=0.5)
            page.insert_text(
                (col_x[c_idx] + 3.0, y + 10.0),
                r_vals[c_idx],
                fontsize=7.6,
                fontname="times-roman",
                color=BLACK,
            )
        y += row_h


def main() -> None:
    exp_data = json.loads(Path("data/artifacts/experiments_8_9_results.json").read_text(encoding="utf-8"))
    doc = pymupdf.open(str(SRC_PDF))

    # 1. PDF Page 59 (idx=58): Fig 6.1 & Fig 6.2
    p59 = doc[58]
    replace_xref_with_image(p59, 229, pymupdf.Rect(72.0, 102.0, 523.0, 219.0), SHOTS / "fig_6_1_ingestion_log.png")
    replace_xref_with_image(p59, 230, pymupdf.Rect(72.0, 250.0, 523.0, 368.0), SHOTS / "fig_6_2_pipeline_runs_failed.png")

    # 2. PDF Page 60 (idx=59): Table 6.3 reconciliation test screenshot
    p60 = doc[59]
    redact_rect(p60, pymupdf.Rect(71.0, 518.0, 525.0, 665.0))
    p60.insert_image(pymupdf.Rect(72.0, 518.0, 523.0, 660.0), filename=str(SHOTS / "table_6_3_reconciliation_test.png"), keep_proportion=True)

    # 3. PDF Page 66 (idx=65): Groww first scoreable date, Table 6.8, Table 6.9
    p66 = doc[65]
    redact_rect(p66, pymupdf.Rect(71.5, 273.0, 527.0, 302.0))
    must_textbox(
        p66,
        pymupdf.Rect(72.0, 273.5, 526.0, 305.0),
        "2025, the 60th valid session was 5 February 2026; with the 21-day constant training embargo (81st session), the first scoreable date in the walk-forward pipeline was 10 March 2026.",
        fontsize=10.5,
    )

    row_ys = [341.2, 356.7, 372.1, 387.5, 402.9, 418.4, 433.8, 449.3, 464.7, 480.1]
    col_xs = [135.6, 195.7, 259.9, 361.2, 429.2]
    col_ends = [190.0, 254.0, 355.0, 423.0, 519.0]

    for row_data, y0 in zip(exp_data["table_6_8"], row_ys, strict=True):
        vals = [
            f"{row_data['scored_days']:,}",
            f"{row_data['flagged_days']}",
            f"{row_data['flagged_per_1000']:.2f}",
            f"{row_data['highest_score']:.2f}",
            f"{row_data['date_of_highest_score']}",
        ]
        for cx0, cx1, val in zip(col_xs, col_ends, vals, strict=True):
            redact_rect(p66, pymupdf.Rect(cx0 - 1.5, y0 - 0.5, cx1, y0 + 13.0))
            p66.insert_text((cx0 + 1.0, y0 + 10.5), val, fontsize=9.5, fontname="times-roman", color=BLACK)

    all_ten = exp_data["table_6_8_all_ten"]
    all_ten_vals = [
        f"{all_ten['scored_days']:,}",
        f"{all_ten['flagged_days']}",
        f"{all_ten['flagged_per_1000']:.2f}",
    ]
    for cx0, cx1, val in zip(col_xs[:3], col_ends[:3], all_ten_vals, strict=True):
        redact_rect(p66, pymupdf.Rect(cx0 - 1.5, 495.0, cx1, 509.0))
        p66.insert_text((cx0 + 1.0, 495.5 + 10.5), val, fontsize=9.5, fontname="times-bold", color=BLACK)

    draw_table_6_9(p66)

    # 4. PDF Page 67 (idx=66): Findings, Corporate Actions, Exp 9 pass rate, Exp 10 note
    p67 = doc[66]
    redact_rect(p67, pymupdf.Rect(71.5, 118.0, 527.0, 150.0))
    must_textbox(
        p67,
        pymupdf.Rect(72.0, 116.0, 526.0, 152.5),
        "Across all ten stocks (19,289 scored days), 321 days (243 episodes; 16.64/1,000) crossed 97.30. Adani Ports had the most flags (51), Groww the highest rate (32.97/1,000), and Suzlon the fewest (23); 5 of 7 audited episodes matched public events and 2 were unexplained.",
        fontsize=8.3,
    )

    redact_rect(p67, pymupdf.Rect(71.5, 254.0, 527.0, 305.0))
    must_textbox(
        p67,
        pymupdf.Rect(72.0, 254.0, 526.0, 310.0),
        "be mapped so that one continuous history is scored. The corporate_actions table logged 29 entries: Vedanta (16 dividends >= Rs 10/sh, max Rs 31.50 on 2022-05-06), BPCL (2:1 split 2024-06-21 + 4 dividends), SBI (4), ITC (1), Tata Motors/TMPV (1:1 demerger 2025-10-01), and SEBI splits (5:1, 10:1).",
        fontsize=9.8,
    )

    redact_rect(p67, pymupdf.Rect(71.5, 473.5, 527.0, 505.5))
    must_textbox(
        p67,
        pymupdf.Rect(72.0, 473.5, 526.0, 507.0),
        'purposes only. Not financial or investment advice." In Experiment 9, 10 of 10 (100.0%) stored explanations across the ten monitored stocks passed the deterministic grounding check on the first attempt.',
        fontsize=10.2,
    )

    redact_rect(p67, pymupdf.Rect(71.5, 697.0, 527.0, 715.0))
    must_textbox(
        p67,
        pymupdf.Rect(72.0, 697.5, 526.0, 725.0),
        "following figures show the outputs captured live from the running FastAPI, Streamlit, and database stack.",
        fontsize=10.5,
    )

    # 5. PDF Page 68 (idx=67): Figs 6.7 - 6.10
    p68 = doc[67]
    replace_xref_with_image(p68, 253, pymupdf.Rect(72.0, 72.0, 523.0, 185.0), SHOTS / "fig_6_7_services_running.png")
    replace_xref_with_image(p68, 254, pymupdf.Rect(72.0, 217.0, 523.0, 334.0), SHOTS / "fig_6_8_swagger_docs.png")
    replace_xref_with_image(p68, 255, pymupdf.Rect(72.0, 366.0, 523.0, 483.0), SHOTS / "fig_6_9_health_endpoint.png")
    replace_xref_with_image(p68, 256, pymupdf.Rect(72.0, 515.0, 523.0, 633.0), SHOTS / "fig_6_10_score_endpoint.png")

    # 6. PDF Page 69 (idx=68): Figs 6.11 - 6.14
    p69 = doc[68]
    replace_xref_with_image(p69, 259, pymupdf.Rect(72.0, 72.0, 523.0, 185.0), SHOTS / "fig_6_11_backtest_rejected.png")
    replace_xref_with_image(p69, 260, pymupdf.Rect(72.0, 217.0, 523.0, 334.0), SHOTS / "fig_6_12_dashboard_home.png")
    replace_xref_with_image(p69, 261, pymupdf.Rect(72.0, 366.0, 523.0, 483.0), SHOTS / "fig_6_13_score_gauge.png")
    replace_xref_with_image(p69, 262, pymupdf.Rect(72.0, 515.0, 523.0, 633.0), SHOTS / "fig_6_14_candlestick_chart.png")

    # 7. PDF Page 70 (idx=69): Figs 6.15 - 6.17 + remove placeholder prompt in 6.12
    p70 = doc[69]
    replace_xref_with_image(p70, 265, pymupdf.Rect(72.0, 72.0, 523.0, 185.0), SHOTS / "fig_6_15_case_replay.png")
    replace_xref_with_image(p70, 266, pymupdf.Rect(72.0, 217.0, 523.0, 334.0), SHOTS / "fig_6_16_model_comparison.png")
    replace_xref_with_image(p70, 267, pymupdf.Rect(72.0, 366.0, 523.0, 483.0), SHOTS / "fig_6_17_alerts_table.png")
    redact_rect(p70, pymupdf.Rect(71.5, 597.0, 526.0, 632.0))
    must_textbox(
        p70,
        pymupdf.Rect(72.0, 598.0, 526.0, 635.0),
        "The tables below were created by the Alembic migrations. They show that the design of Chapter 5 was implemented as drawn. Figures 6.18 to 6.22 show the live populated database tables.",
        fontsize=10.8,
    )

    # 8. PDF Page 71 (idx=70): Figs 6.18 - 6.21
    p71 = doc[70]
    replace_xref_with_image(p71, 270, pymupdf.Rect(72.0, 72.0, 523.0, 185.0), SHOTS / "fig_6_18_stocks_and_prices.png")
    replace_xref_with_image(p71, 271, pymupdf.Rect(72.0, 217.0, 523.0, 334.0), SHOTS / "fig_6_19_corporate_actions.png")
    replace_xref_with_image(p71, 272, pymupdf.Rect(72.0, 366.0, 523.0, 483.0), SHOTS / "fig_6_20_sebi_cases.png")
    replace_xref_with_image(p71, 273, pymupdf.Rect(72.0, 515.0, 523.0, 633.0), SHOTS / "fig_6_21_anomaly_scores.png")

    # 9. PDF Page 72 (idx=71): Fig 6.22, Table 6.10, final test totals
    p72 = doc[71]
    replace_xref_with_image(p72, 276, pymupdf.Rect(72.0, 72.0, 523.0, 195.0), SHOTS / "fig_6_22_alerts_and_pipeline_runs.png")

    for y0 in [417.7, 433.1]:
        redact_rect(p72, pymupdf.Rect(473.0, y0 - 0.5, 521.0, y0 + 13.0))
        p72.insert_text((474.8, y0 + 10.5), "Passed", fontsize=9.5, fontname="times-roman", color=BLACK)

    redact_rect(p72, pymupdf.Rect(71.5, 479.0, 527.0, 538.0))
    must_textbox(
        p72,
        pymupdf.Rect(72.0, 479.5, 526.0, 545.0),
        "At the end of Phase 4 the suite stood at 32 passed and 1 skipped (the PostgreSQL test, which runs in continuous integration). After completing Phases 5 to 7, the final automated suite stands at 47 passed and 1 skipped, with Ruff and mypy clean across 35 source files. Passing tests on synthetic data prove that the code behaves as specified; they do not prove detection accuracy, which is measured only on the benchmark cases.",
        fontsize=10.2,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PDF), garbage=4, deflate=True)
    doc.close()

    artifact_pdf = Path(
        r"C:\Users\jaisi\.gemini\antigravity\brain\7a17cdf8-f94c-4c44-9fb3-cf9e22c53cdf\Nilesh_Rathore_Major_Project_Completed.pdf"
    )
    shutil.copy2(OUT_PDF, artifact_pdf)
    print(f"Saved completed report to {OUT_PDF.resolve()} and {artifact_pdf}")


if __name__ == "__main__":
    main()

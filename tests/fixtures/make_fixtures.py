"""Regenerate tests/fixtures/sample.pdf from sample.txt (needs fpdf2, a dev dependency)."""
from pathlib import Path

from fpdf import FPDF

HERE = Path(__file__).parent


def main() -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in (HERE / "sample.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(4)
    pdf.output(str(HERE / "sample.pdf"))
    print("wrote", HERE / "sample.pdf")


if __name__ == "__main__":
    main()

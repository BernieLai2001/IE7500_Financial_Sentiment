#!/bin/bash
# Builds report/Final_Report.pdf (and an editable .docx) from the Markdown sources.
# Requires pandoc and Google Chrome (headless printing).
set -e
cd "$(dirname "$0")"
mkdir -p build
../.venv/bin/python fill_report.py   # inserts the numbers from results/ into part_c.md -> part_c_filled.md
{ cat part_a.md; echo; echo; cat part_b.md; echo; echo; cat part_c_filled.md; } > build/Final_Report.md
pandoc build/Final_Report.md -s --resource-path=.:.. --css=../report.css -o build/Final_Report.html --metadata lang=en
pandoc build/Final_Report.md --resource-path=build -o Final_Report.docx
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=Final_Report.pdf "file://$PWD/build/Final_Report.html" 2>/dev/null
echo "built Final_Report.pdf"

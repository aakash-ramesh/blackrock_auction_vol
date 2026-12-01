DAILY MODEL FINAL PRESENTATION - BEAMER

Start with daily_model_final.pdf (32 main slides + 5 appendix slides).
The main slides have a approximately 23-minute speaking guide, leaving 2 minutes within the 25-minute slot.

EDIT ONE SLIDE AT A TIME
1. Open the numbered .tex file in slides/. Each file contains one frame.
2. Edit text, formulas or PGFPlots coordinates. Slide numbers and titles are in slide_index.csv.
3. Run: bash build_final.sh (from this directory), or from the project root:
   bash "final presentation/beamer/build_final.sh"
4. Review daily_model_final.pdf.

The master daily_model_final.tex controls order through input statements.
Theme, fonts, colors and common macros live in theme.tex.
Sources and speaker notes are in each slide file. speaker_notes.txt is a convenient text copy.
The charts are vector PGFPlots objects. Opening plot coordinates regenerate from included data snapshots.
All other editable plotted values are directly in each slide source, with evidence snapshots in data/.
The original six-slide opening deck remains as daily_model_opening.tex/pdf.

COMPILATION
Requires Python 3 and Tectonic or latexmk with Beamer and PGFPlots. First compilation can download TeX packages/fonts.
A plain Tectonic command also works: tectonic daily_model_final.tex
No model training or source Parquet files are required to edit and compile this package.

EVIDENCE
Published studies, reconstructed predictions and fresh historical refits are distinguished on slides and in notes.
2025 is retrospective confirmation. The final comparison preserves original cohorts.
data/source_manifest.json records source hashes for the numerical snapshots used during authoring.

Do not rerun author_full_deck.py after manual slide edits: it is the initial authoring script and overwrites slides 07 onward. It requires the full project repository and its Python environment. build_final.sh never calls it.

CURRENT MODEL CHAPTERS
See chapter_outline.txt for the four-part modeling sequence and slide ranges.
Slides 1-14 are unchanged from the previous opening revision. The compact-tree rerun slide and Tweedie material are excluded.

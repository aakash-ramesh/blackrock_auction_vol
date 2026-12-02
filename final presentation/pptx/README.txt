PowerPoint daily-model presentation

Current deliverable: ../output/daily_model_visual_revision.pptx
Reference design: ../ref/Final_Presentation_Regime_Basket_Classroom_v3.pptx
28 main slides and five backup slides.

Editable PowerPoint elements include text, tables, diagrams, heatmap cells and six data charts. Eight plots are embedded figures, with provenance in speaker notes. Notebook figures and the target-distribution graphic are prepared by prepare_visuals.py. The deck is built by ../.build/build_visual_ppt.mjs using deck_content.json, the reference, and prepared data in ../.build/visual_assets/.

Fresh regime experiment
research/run_regime.py builds a separate source panel and fits matched champion-control and champion-plus-state-covariate models. Four prior-close covariates, 2022-2024 development and 2025 retrospective confirmation. Historical champion configurations are held fixed; each candidate chooses its tree count on the previous year. All eligible test rows are scored.
Generated research panel and row-level predictions are intermediate artifacts, not presentation deliverables.

Bias results use Alisa's saved 16f and 16g studies, not newly claimed fits.

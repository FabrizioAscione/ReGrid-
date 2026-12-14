# ReGrid graphical interface

ReGrid can be used either from the command line through `main.py` or through the optional Streamlit graphical interface in `app.py`.

## Start the interface

ReGrid is currently validated with **Python 3.10** because of the pinned OpenSeesPy version.

After creating and activating the virtual environment and installing `requirements.txt`, start the GUI with:

```bash
python -m streamlit run app.py
```

On Windows, `run_gui.bat` can also be used after the `.venv` environment has been created.

## Available workflows

The interface provides four guided workflows:

- **Analysis** — structural analysis of a user-defined gridshell geometry.
- **Mechanical design** — EC3-based section optimisation followed, optionally, by nonlinear analysis.
- **Reuse-based design** — mechanical design combined with reclaimed-stock matching, optional corrosion scenarios, cutting constraints and optional nonlinear analysis.
- **Optimisation** — single- or multi-objective genetic optimisation, with or without reclaimed steel. Structural, environmental, cost and reuse-related objectives can be selected from the objectives implemented in ReGrid.

Only parameters relevant to the selected workflow are shown. Parameters not exposed in the simplified GUI are preserved from `config.yaml`.

## Configuration handling

The GUI passes each run's own YAML file to the analysis engine. You can reopen or reproduce the run using the configuration at:

```text
outputs/gui_run_YYYYMMDD_HHMMSS/config_used.yaml
```

This keeps the command-line and GUI workflows independent and reproducible.
To repeat a run, pass its YAML file to `python main.py --config PATH`. The
engine records the effective input overrides in `run_settings.json` for the
saved-Pareto tools. Existing commands using `unitled.py --batch-config PATH`
continue to accept JSON overrides.

## Results

Each GUI run receives its own output directory. The **Results** page automatically detects saved figures and result files and provides:

- figure gallery;
- CSV and JSON previews;
- automatic Excel workbook containing the CSV result tables;
- individual file downloads;
- complete run ZIP download;
- execution log (`run.log`).

The interface calls `main.py`, which uses the same engine as the batch tools in `unitled.py`.

## Diagonal topology optimisation

In the **Optimisation** workflow, open **Geometry and topology search domain** and enable
**Use grid diagonals as genetic design variables**.

For quadrilateral face meshes, ReGrid creates one binary design variable for each
symmetry-linked diagonal group in the +x/+y quarter of the grid. The variable is
mirrored over the complete structure before analysis:

- `0` = diagonal absent;
- `1` = diagonal present.

The selected topology is used by the mechanical optimiser, structural checks,
reuse matching and subsequent nonlinear analyses. Available candidate patterns are
`alternating`, `slash` and `backslash`.


For a triangular mesh, use **Optimise the presence of triangular-mesh diagonals**.
Choose mirrored or independent decisions. This mode retains the integration faces
for area loads when structural diagonals are switched off.

The **Check torsional and flexural-torsional buckling in compression** option
applies to L, 2L and 4L sections of classes 1–3. New runs enable it by default.
It contributes to section sizing and the final DCR using the assigned steel
grade. In GA runs, matching also screens stock against the estimated axial
demand before the final structural reanalysis.

The check uses the equivalent open profiles and the same effective length
`beta × L` for flexure and torsion, with free warping and fork end conditions.
It checks axial compression alongside the existing bending interactions.
The CSV columns `torsional_buckling` and `torsional_dcr_max` record the setting
and the governing torsional utilisation among checked members. Start a new run
to enable it on a problem with older cached evaluations. The command
`check_saved_pareto_torsional_buckling.py` remains available for checking archived
Pareto candidates independently.

The optimal-section exporter accepts `--color-by section` or `--color-by area`.
Use `--new-only` to export the fixed-base model with new steel only.

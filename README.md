# ReGrid-
ReGrid is a Python toolkit for the parametric modelling, structural analysis and reuse-based stock-constrained structural optimisation of gridshell structures. The project uses OpenSeesPy to perform elastic static analysis, linear buckling analysis, nonlinear load-path analysis and mechanical optimisation. 


<img width="800" height="400" alt="Screenshot 2026-11-18 195154" src="https://github.com/user-attachments/assets/b9807cc1-483b-41dc-96d9-257850b67047" />

Features
Parametric geometry: Generate barrel vaults, parabolic domes, hypar surfaces and Kiewitt-8 domes by specifying dimensions, rise and mesh subdivisions.
Mesh generation: Create quadrangular or triangular grids and identify structural nodes, members and boundary sets.
Structural analysis: Use OpenSeesPy to run elastic static analyses, linear buckling analyses and nonlinear load-path analyses. Nonlinear runs support force, displacement and arc-length control.
Design checks and section sizing: Assign steel sections to members, evaluate structural demand and perform Eurocode 3 checks. Mechanicl optimisation (section-sizing) routines can search a section catalogue against selected design criteria (maximum demand-to-capacity-ratio, maximum displacement, linear buckling factor)
Optimization: Use genetic algorithms to explore geometry and section-design alternatives. Multi-objective runs can compare criteria such as mass, cost, environmental impact and reuse-related measures, with Pareto-front tools for examining trade-offs.
Reuse and corrosion: Optionally match structural members to reclaimed steel stock, account for cutting and leftover material, and model corrosion-related section loss.
Results and exports: Produce plots, reports and CSV summaries, export geometry to DXF, and save optimization results for later review.
Workflow
<img width="400" height="300" alt="image" src="https://github.com/user-attachments/assets/128ee709-e52b-4a18-bd08-96c02acd4639" />



The analysis workflow starts with user-defined geometry and mesh parameters. The generated structure is then assigned material and section properties, boundary conditions and loads. Depending on the chosen settings, the project runs structural analyses and design checks, or evaluates candidate designs through optimization. Optional reuse and corrosion workflows can be included in this process.
<img width="500" height="350" alt="image" src="https://github.com/user-attachments/assets/5f85896d-4669-420b-960c-e93e90e8016a" />


The code is organized into modules for geometry, meshing, analysis, optimization, visualization and data export. Configuration options and batch tools support running different cases without manually rebuilding each model.

The project is intended as a configurable research environment: available analyses and optional workflows depend on the selected settings and input data.
# ReGrid

**ReGrid** is a Python research toolkit for the parametric modelling, structural analysis, and reuse-based stock-constrained optimisation of steel gridshell structures. The framework uses **OpenSeesPy** for structural analysis and combines structural verification, section sizing, reclaimed-member matching, corrosion modelling, and genetic / multi-objective optimisation within a configurable workflow.

The code was developed as part of research on the direct reuse of structural steel components and the design of gridshells constrained by the characteristics of available reclaimed-element inventories.

## Main features

### Parametric geometry
Generate different gridshell geometries from a limited set of geometric parameters, including:

- barrel vaults;
- parabolic domes;
- hyperbolic paraboloids (hypar surfaces);
- Kiewitt-8 domes.

### Mesh generation
Create quadrangular or triangular structural grids and automatically identify nodes, members, boundary sets, and geometric subsets required by the analysis and optimisation routines.

### Structural analysis
Use OpenSeesPy to perform:

- linear elastic static analysis;
- linear buckling analysis;
- nonlinear load-path analysis;
- force-control, displacement-control, and arc-length nonlinear solution strategies.

### Design checks and section sizing
Assign steel sections to grid members and evaluate structural demand through dedicated verification routines. The mechanical optimisation workflow includes Eurocode 3 member checks and can search a steel-section catalogue while accounting for criteria such as:

- maximum demand-to-capacity ratio (DCR);
- maximum displacement;
- linear buckling load multiplier;
- Merchant–Rankine-based performance constraints.

### Stock-constrained optimisation
Use genetic and multi-objective optimisation procedures to explore geometry and section-design alternatives under reclaimed-stock constraints. The framework can compare competing objectives such as:

- structural mass / structural efficiency;
- embodied carbon;
- economic cost;
- reuse-related performance measures.

Pareto-front utilities are included to support the interpretation and comparison of alternative design solutions.

### Reuse and corrosion
The reuse workflow can:

- match structural members with available reclaimed steel elements;
- consider geometric and mechanical compatibility;
- manage cutting operations and residual material;
- update the available stock during the matching process;
- model corrosion-related cross-section loss;
- generate modified reclaimed-stock databases under selected corrosion scenarios.

### Results and export
The project includes utilities for:

- structural and optimisation plots;
- CSV and text reports;
- Pareto-front visualisation;
- DXF geometry export;
- saving and reloading optimisation results;
- batch execution of multiple optimisation cases.

## Workflow

The general workflow starts from user-defined geometry, mesh, material, section, load, and boundary-condition parameters. The generated structural model is then analysed and checked according to the selected analysis settings.

Depending on the active options, ReGrid can perform a conventional structural analysis, mechanical section optimisation, or a reuse-based stock-constrained optimisation. When reuse is enabled, the structural solution is matched against a database of reclaimed elements, optionally including corrosion-related degradation and residual-stock management. Multi-objective procedures can then explore trade-offs among structural, environmental, and economic performance.

The code is organised as a configurable research environment: available analyses and optional workflows depend on the selected settings and input data.

## Repository structure

The application, tests, input catalogues and example are in the [ReGrid directory](ReGrid/). Run the commands below from that directory.

| Component | Main files |
| --- | --- |
| Main workflow and runtime configuration | `main.py`, `unitled.py`, `regrid_config.py` |
| Geometry and mesh generation | `geometry.py`, `mesh.py`, `triangulated_grid.py` |
| Materials and steel-section data | `materials.py`, `import_section.py`, `sections_1.csv` |
| OpenSees model and analyses | `OS_*.py` |
| Structural checks and simplified performance | `Structural_check.py`, `Merchant_Rankine.py` |
| Reclaimed-stock matching | `reuse_matching.py` |
| Genetic / multi-objective optimisation | `reuse_genetic_opt.py`, `reuse_genetic_evaluator.py`, `genetic_grid_helpers.py` |
| Corrosion modelling | `corrosion.py`, `section_corrosion.py` |
| Reclaimed-element databases | `Database_reuse_1.csv`, `Database_reuse_2.csv` |
| Batch and post-processing utilities | `run_ga_batch.py`, `run_ga_headless.py`, Pareto and export scripts |

Additional notes on the mechanical optimisation workflow are provided in [`OPT_MECH_2_EXPLANATION.txt`](ReGrid/OPT_MECH_2_EXPLANATION.txt).

## Special Features

ReGrid includes two graphical interfaces designed to simplify both the definition of the analysis workflow and the post-processing of optimisation results.

### ReGrid Graphical User Interface

A dedicated Streamlit-based graphical user interface is provided through `app.py`. The interface allows users to configure and run ReGrid without directly modifying the source code or the `config.yaml` file.

Different workflows can be selected depending on the purpose of the analysis, including:

- structural analysis;
- mechanical design and section optimisation;
- reuse-based design using reclaimed steel inventories;
- single- and multi-objective structural optimisation, with or without steel reuse.

The interface dynamically displays only the parameters relevant to the selected workflow, including geometry, loading conditions, structural constraints, reclaimed-stock properties, corrosion scenarios, optimisation settings and nonlinear analysis options.

After completion of the analysis, the interface also provides direct access to the generated results, including figures, CSV files, Excel workbooks, DXF files and complete result packages.

The GUI can be launched with:

```bash
python -m streamlit run app.py
```

or, on Windows, through the provided `run_gui.bat` file.

### Interactive Pareto-Front Selection

For multi-objective optimisation problems, ReGrid also includes a dedicated Pareto-front graphical interface for the interactive exploration of non-dominated solutions.

Once the optimisation process is completed, the interface allows the user to inspect the Pareto front and select individual solutions according to the preferred trade-off between the considered objectives, such as structural performance, embodied carbon and economic cost.

From the Pareto-selection interface, the user can also:

- select a preferred Pareto-optimal solution for further investigation;
- launch nonlinear structural analysis directly on the selected solution;
- perform nonlinear analyses on multiple Pareto solutions;
- continue the optimisation process by launching additional generations;
- compare selected reuse-based solutions with reference structural configurations.

This feature allows the optimisation process to remain interactive, enabling the user to move from the exploration of alternative design solutions to detailed nonlinear verification without restarting the complete ReGrid workflow.
## Requirements

The current environment was developed and tested with **Python 3.10** on Windows. The dependency versions and ranges are listed in [`requirements.txt`](ReGrid/requirements.txt).

Main dependencies include:

- OpenSeesPy;
- NumPy;
- SciPy;
- Matplotlib;
- pymoo;
- openpyxl.

> **Platform note:** `requirements.txt` reproduces the tested Windows environment and includes `openseespywin`. Users on other operating systems may need to adapt the OpenSeesPy installation accordingly.

## Installation

Clone or download the repository, then create a dedicated Python environment. For example, on Windows:

```bash
cd ReGrid
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The local `.venv` directory is intentionally excluded from version control.

## Running ReGrid

The current main research script is:

```bash
python main.py
```

The main model and analysis options are defined in [config.yaml](ReGrid/config.yaml). Use `python main.py --config PATH` to run a different YAML file. These include geometry, mesh, section catalogue, corrosion settings, loading, reclaimed-stock matching, and optimisation parameters.

By default, generated results are written to an `outputs/` directory. Generated outputs are excluded from Git version control.

For automated studies, the repository also contains batch and headless execution utilities such as `run_ga_batch.py` and `run_ga_headless.py`.

Use [run_gui.bat](ReGrid/run_gui.bat) on Windows or run
`python -m streamlit run app.py` from the application directory. See the [GUI guide](ReGrid/README_GUI.md)
for both diagonal optimisation modes and the torsional and flexural-torsional axial checks.

Run the automated tests with `python -m unittest discover -v` from the same directory.
[Published example results](ReGrid/gui_run_20261119_164056/) illustrate a previous GUI run.
Scripts that process specific archived Pareto or SAP2000 case studies require their corresponding external datasets.

## Input data

The repository includes the steel-section catalogues and reclaimed-element databases required by the current research workflow. In particular:

- `sections_1.csv` is used as the default steel-section catalogue in the main workflow;
- `Database_reuse_2.csv` is used as the default reclaimed-stock database when reuse matching is activated.

Users replacing these datasets should preserve the expected column structure and units used by the corresponding import and matching routines.

## Research use and citation

If you use this code, or part of the methodology implemented in this repository, in your research, please cite the associated publications listed in [`CITATION.md`](CITATION.md).

The two principal references are:

1. **Ascione, F., Esposito, F., Faiella, D., Mele, E. (2026).** *Reuse Based Design of Steel Gridshells Through Multi-Objective Optimization.* In: Zanon, R., Nastri, E., Simoncelli, M., Paolacci, F. (eds), Proceedings of the XXX Congress CTA 2026. Lecture Notes in Civil Engineering, vol. 942. Springer, Cham. https://doi.org/10.1007/978-3-032-39505-4_10

2. **Ascione, F., Esposito, F., Faiella, D., Mele, E. (2025).** *Steel reuse for sustainable design of large-span structures: The case of gridshells.* Journal of Constructional Steel Research, 234, 109743. https://doi.org/10.1016/j.jcsr.2025.109743

## Research software notice

ReGrid is research software developed for scientific investigation of structural optimisation and structural-steel reuse. It is **not a certified structural-design package**. Results intended for engineering applications should be independently verified and checked against the applicable design standards, modelling assumptions, and project-specific requirements.

## Authors

**Fabrizio Ascione**
Department of Structures for Engineering and Architecture, University of Naples Federico II, Naples, Italy.





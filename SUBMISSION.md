# Pricing the Gridiron: NFL Draft Mispricing and Player Value

Ethan Young
MSBA Capstone
Advisor: Dr. Paarsch
University of Central Florida

## What this project is

This project asks whether the premium NFL teams pay for early draft picks is worth
what those picks actually deliver. I answer it with two models estimated on the same
panel of drafted players: a discrete-time hazard model of how long a career lasts, and
a revealed-preference value floor read off the salary cap. Composed together, they give
expected surplus by draft slot, which is where the loser's-curse question gets settled.
The full argument is in `Papers/Paper.pdf`.

This README is the manifest for the results. It says what is in each folder and how
to rebuild the paper from the code, so that someone who has never seen the project can
run it and understand what they are looking at.

## How to build everything

From inside this `Project` directory, run the pipeline script:

    bash DoWork.sh

It runs in staged order. Each stage builds on the last, and every step prints `ok` or
`FAILED` with a pointer to its log under `Output/Logs/`. In order, the stages are:

1. Build the raw files into the person-year panels.
2. Estimate the career-length hazard model and its benchmarks.
3. Estimate the value model, the quantile-regression floors read off the cap.
4. Compose survival and value into expected surplus, and run the Markov and
   validation analyses.
5. Generate the figures into `Figures/` and the tables into `Papers/Tables/`.
6. Compile the paper in `Papers/` from its section files.

When it finishes, the compiled paper is `Papers/Paper.pdf`. Figures and tables are
regenerated from the built data before the paper is compiled, so the numbers in the
paper always match the current output.

## What you need installed

The pipeline uses Python and R. On the machine I tested it on (net2589, Red Hat
Enterprise Linux 8.10) both were present, along with a C and Fortran compiler for any
package that builds from source. The Python scripts import these packages, none of
which ship with a base Python:

    pandas, numpy, scikit-learn, matplotlib, scipy, lifelines, pyarrow

If they are not already available, install them into your own space without root:

    pip3 install --user pandas numpy scikit-learn matplotlib scipy lifelines pyarrow

The R scripts use `survival` and `ggplot2`, both of which were already on the test
machine. The paper is compiled with `pdflatex` and `bibtex` and uses a local
`chicago.bst` that ships inside `Papers/`.

## What is in each folder

`Code/` holds every script, grouped by stage.

- `Code/01_Collect/` collects the raw data by scraping and pulling from public
  sources. This stage does not need to be run to rebuild the paper. The built data
  it produces is already provided, so the pipeline starts from that rather than
  re-scraping. The collection scripts are included so the full path from raw sources
  to the analysis data is on the record, and how they were used is described in the
  data appendix of the paper.
- `Code/02_Build/` turns the raw files into the person-year panels the models use.
  This is where the core 30,046 person-season panel is built, along with the value,
  skill-subset, complete-case, and defensive-production versions.
- `Code/03_Estimate/` holds the estimation, split by model. `Duration/` is the
  career-length hazard model, the Cox life tables, and the predictive benchmarks.
  `Value/` is the quantile-regression value floors. `Surplus/` composes survival and
  value into expected surplus by slot and by position. `Markov/` is the three-state
  contract-cycle model and the two-contract surplus decomposition. `Validation/` is
  the leave-one-cohort-out draft backtest and the pick and quarterback checks.
- `Code/04_Figures/` generates the figures the paper uses.

`Data/` holds the analysis data. `Data/Raw/` holds the built inputs the pipeline reads
from, including the core tables and the positional value index. `Data/Processed/` holds
the derived files the build and estimation stages write. The data appendix in the paper
describes how the raw sources became these files.

`Figures/` holds the generated figures, in subfolders by topic (`Duration`, `Value`,
`Surplus`, `Validation`, `Markov`, `Diagnostics`). The paper reads figures from these
subfolders.

`Papers/` holds the paper itself. `Paper.tex` is the main file and `Appendices.tex`
holds the data and methods appendices. `references.bib` and the local `chicago.bst`
handle the bibliography, and `Tables/` holds the generated tables the paper inputs.
`Paper.pdf` is the compiled result.

`Output/` holds run output. `Output/Logs/` holds one log per pipeline step, which is
where to look when a step reports `FAILED`. `Output/Summaries/` holds the printed
result summaries from the estimation scripts.

`Sandbox/` is my working area for one-off checks. Nothing in the pipeline depends on it.

## Notes on how the project is organized

The collection stage is separated from the rest on purpose. The path from the public
sources to the built analysis data is real work, but it does not need to be rerun to
reproduce the paper, so the pipeline starts from the built data and the collection
scripts are kept for reference. How the raw sources were unpacked and turned into the
analysis data is documented in the data appendix, variable by variable.

The pipeline is ordered so that derived files are always rebuilt from their inputs
before anything downstream uses them. I tested this by wiping every derived file and
running the pipeline from a clean state, which is the surest way to catch a step that
was quietly reading a leftover file instead of building its own. Running `DoWork.sh`
from a fresh copy of this folder reproduces the figures, the tables, and the paper.

#!/bin/sh
# ============================================================================
# DoWork.sh
# ----------------------------------------------------------------------------
# Reproduces the entire project from the raw data in Data/Raw/.
#
# RUN FROM THE PROJECT ROOT:
#     cd NFLCAPSTONE
#     sh DoWork.sh
#
# Every path inside every script is relative to this folder, so the pipeline
# behaves the same on a Mac and on a Linux server.
#
# WHAT IT DOES, IN ORDER
#   1  Build      turns raw files into the person-year panels
#   2  Duration   the career-length hazard model and its validation
#   3  Value      the revealed-preference value floors
#   4  Surplus    combines duration and value into surplus by draft slot
#   5  Validation tests the result against realized second contracts
#   6  Markov     the three-state contract model and what follows from it
#   7  R survival Kaplan-Meier, Nelson-Aalen, Cox, discrete-time hazard
#   8  Figures    every PDF, then sorted into Figures/ subfolders
#
# OUTPUT
#   Data/Processed/   every estimated table
#   Figures/          every PDF, sorted into subfolders by topic
#   Output/Logs/      one log per step, so a failure can be traced
#   Output/Summaries/ the text summaries the estimators write
#
# NOTE ON DATA COLLECTION
#   The download step is deliberately commented out below. It calls the nflverse
#   API, needs a network connection, takes a long time, and would overwrite
#   Data/Raw/. The raw files are already included, so the pipeline is fully
#   reproducible without network access. The collection code is kept in
#   Code/01_Collect/ so the origin of the data is documented.
# ============================================================================

LOGDIR="Output/Logs"
mkdir -p "$LOGDIR" Output/Summaries Data/Processed Figures

STEPS=0
FAILED=0
FAILED_LIST=""
START=$(date +%s)

# run <label> <command...>
run() {
    label="$1"
    shift
    STEPS=$((STEPS + 1))
    log="$LOGDIR/$(printf '%02d' $STEPS)_${label}.log"
    printf "  %-52s" "$label"
    if "$@" > "$log" 2>&1; then
        echo "ok"
    else
        echo "FAILED  (see $log)"
        FAILED=$((FAILED + 1))
        FAILED_LIST="$FAILED_LIST\n    $label   ->  $log"
    fi
}

banner() {
    echo ""
    echo "============================================================"
    echo "$1"
    echo "============================================================"
}

echo "============================================================"
echo "NFL DRAFT MISPRICING: FULL PIPELINE"
echo "  started $(date)"
echo "  working directory $(pwd)"
echo "============================================================"

# ----------------------------------------------------------------------------
# 0. DATA COLLECTION (commented out on purpose; see the note above)
# ----------------------------------------------------------------------------
# run "collect_nfl_data"   python3 Code/01_Collect/collect_nfl_data.py
# run "pull_nfl_data"      python3 Code/01_Collect/pull_nfl_data.py

# ----------------------------------------------------------------------------
# 0b. DECOMPRESS THE RAW DATA
# ----------------------------------------------------------------------------
# The raw CSVs are stored gzipped, since a few of them are larger than what a
# repository will hold comfortably. This step unpacks any archive that has no
# matching CSV next to it and leaves the archive alone. Running the pipeline a
# second time skips this entirely, because the files are already there.
banner "0. DECOMPRESS  unpack the raw data"

RESTORED=0
PRESENT=0
find Data/Raw -name '*.gz' -type f > "$LOGDIR/_gzlist.tmp" 2>/dev/null
while IFS= read -r gz; do
    [ -z "$gz" ] && continue
    plain=$(echo "$gz" | sed 's/\.gz$//')
    if [ -f "$plain" ]; then
        PRESENT=$((PRESENT + 1))
        continue
    fi
    printf "  %-52s" "$(basename "$plain")"
    if gunzip -c "$gz" > "$plain" 2>/dev/null; then
        echo "ok"
        RESTORED=$((RESTORED + 1))
    else
        echo "FAILED"
        rm -f "$plain"
        FAILED=$((FAILED + 1))
        FAILED_LIST="$FAILED_LIST\n    decompress $(basename "$plain")"
    fi
done < "$LOGDIR/_gzlist.tmp"
rm -f "$LOGDIR/_gzlist.tmp"

echo "  unpacked $RESTORED file(s), $PRESENT already in place"

# ----------------------------------------------------------------------------
# 1. BUILD THE PANELS
# ----------------------------------------------------------------------------
banner "1. BUILD  raw files into person-year panels"

# the master panel: 21 cohorts, one row per player-season
# the duration table is built first from the raw tables, then the
# person-year panel; everything downstream (and the R survival
# scripts) reads these rather than rebuilding them.
if command -v Rscript >/dev/null 2>&1; then
  run "build_duration_table" Rscript Code/02_Build/build_duration_table.R
else
  echo "  [skip] build_duration_table (Rscript not found)"
fi
run "build_person_year"         python3 Code/02_Build/build_person_year.py

run "build_multi_cohort"        python3 Code/02_Build/build_multi_cohort.py --all

# specification subsets (core, combine, contracts); also fits each one
run "build_multi_cohort_specs"  python3 Code/02_Build/build_multi_cohort_specs.py

# contract panel for the value model, plus the draft cross-section
run "build_value_data"          python3 Code/02_Build/build_value_data.py

# adds offensive production to the panel and the retention panel
run "augment_production"        python3 Code/02_Build/augment_production.py \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --panel Data/Processed/retention_panel.csv \
    --player-stats Data/Raw/player_stats/player_stats_seasonal.csv

# skill-position subsets, with and without production
run "build_skill_subset"        python3 Code/02_Build/build_skill_subset.py

# listwise-complete subset, used as the missing-data robustness check
run "make_complete_case"        python3 Code/02_Build/make_complete_case.py

# defensive production composite and the duration-ready defensive panel
# Two defensive panels are built. The canonical one covers all cohorts and is
# the only run that writes the shared composite. The matched one carries the
# same time-varying controls as the offensive specification, at the cost of the
# 2012 cohort restriction those controls require. Reporting both separates the
# sample question from the control question, which reading a single defensive
# number against the offensive one cannot do.
run "build_defensive_production" python3 Code/02_Build/build_defensive_production.py \
    --def-stats Data/Raw/player_stats/player_stats_def_seasonal.csv \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --outdir Data/Processed --stem defensive

run "build_defensive_matched"   python3 Code/02_Build/build_defensive_production.py \
    --def-stats Data/Raw/player_stats/player_stats_def_seasonal.csv \
    --person-year Data/Processed/multi_cohort_full_person_year.csv \
    --outdir Data/Processed --stem defensive_full

# ----------------------------------------------------------------------------
# 2. DURATION MODEL
# ----------------------------------------------------------------------------
banner "2. DURATION  the career-length hazard model"

# headline specification: the one reported in the paper
run "duration_contracts"   python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_contracts

# the remaining specifications, to show the pick effect does not shrink
# multi_cohort_full is the headline plus snap share, injury, and team quality,
# on cohorts 2012 and later. It separates adding those controls from adding
# production, which the prod specification previously did in one step.
run "duration_contracts2012" python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_contracts2012
run "duration_full"        python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_full
run "duration_complete"    python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_complete
run "duration_prod"        python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_prod
run "duration_skill"       python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_skill
run "duration_prod_skill"  python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input multi_cohort_prod_skill
run "duration_defensive"   python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input defensive
run "duration_defensive_full" python3 Code/03_Estimate/Duration/estimate_duration_model.py \
    --input defensive_full

# continuous-time cousin, as a check that the result is not a modelling artifact
run "cox_lifetables"       python3 Code/03_Estimate/Duration/estimate_cox_lifetables.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --outdir Data/Processed

# does a machine-learning model beat the interpretable logit? (it does not)
run "hazard_benchmark_core"    python3 Code/03_Estimate/Duration/estimate_hazard_benchmark.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --features core --outdir Data/Processed
run "hazard_benchmark_combine" python3 Code/03_Estimate/Duration/estimate_hazard_benchmark.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --features combine --outdir Data/Processed

# threshold-dependent view of the same benchmark: confusion matrix, precision,
# recall, per-career-season thresholds. Reuses the same split and models.
run "benchmark_thresholds"     python3 Code/03_Estimate/Duration/benchmark_thresholds.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --features core --test-from 2015 --outdir Data/Processed

# same contest, defensive players only
run "def_benchmark_core"   python3 Code/03_Estimate/Duration/estimate_defensive_benchmark.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --def-prod Data/Processed/defensive_production.csv \
    --features core --outdir Data/Processed
run "def_benchmark_prod"   python3 Code/03_Estimate/Duration/estimate_defensive_benchmark.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --def-prod Data/Processed/defensive_production.csv \
    --features prod --outdir Data/Processed

# are the predicted probabilities honest, not just well ranked?
run "calibration"          python3 Code/03_Estimate/Duration/estimate_calibration.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --outdir Figures

# ----------------------------------------------------------------------------
# 3. VALUE MODEL
# ----------------------------------------------------------------------------
banner "3. VALUE  what a player is worth, read off the cap"

# the headline value floor, at the 85th percentile of sustained cap share
run "value_covariates"     python3 Code/03_Estimate/Value/estimate_value_covariates.py \
    --panel Data/Processed/retention_panel.csv \
    --person-year Data/Processed/multi_cohort_person_year.csv
cp Data/Processed/value_covariate_floors.csv \
   Data/Processed/value_covariate_floors_full.csv 2>/dev/null

# the same floor across 19 quantiles, which is where the positions separate
run "quantile_process_cap" python3 Code/03_Estimate/Value/estimate_quantile_process.py \
    --panel Data/Processed/retention_panel.csv \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --target cap_share --no-bootstrap --outdir Data/Processed
run "quantile_process_apy" python3 Code/03_Estimate/Value/estimate_quantile_process.py \
    --panel Data/Processed/retention_panel.csv \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --target apy_share --no-bootstrap --outdir Data/Processed
run "quantile_process_gtd" python3 Code/03_Estimate/Value/estimate_quantile_process.py \
    --panel Data/Processed/retention_panel.csv \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --target gtd_share --no-bootstrap --outdir Data/Processed

# defensive value floors
run "defensive_value"      python3 Code/03_Estimate/Value/estimate_defensive_value.py \
    --panel Data/Processed/retention_panel.csv \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --def-prod Data/Processed/defensive_production.csv --bootstrap-reps 0 --outdir Data/Processed

# supporting value work
run "player_value"         python3 Code/03_Estimate/Value/estimate_player_value.py \
    --panel Data/Processed/retention_panel.csv \
    --draft Data/Processed/draft_cross_section.csv
run "release_bounds"       python3 Code/03_Estimate/Value/estimate_release_bounds.py \
    --panel Data/Processed/retention_panel.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv
run "release_repricing"    python3 Code/03_Estimate/Value/estimate_release_repricing.py \
    --panel Data/Processed/retention_panel.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv

# skill-only floors, needed for the quarterback premium test below.
# The estimator writes to a fixed filename, so the full-sample version is put
# back afterwards to keep the downstream scripts reading the right file.
run "value_floors_skill"   python3 Code/03_Estimate/Value/estimate_value_covariates.py \
    --panel Data/Processed/retention_panel_prod_skill.csv \
    --person-year Data/Processed/multi_cohort_prod_skill_person_year.csv
cp Data/Processed/value_covariate_floors.csv \
   Data/Processed/value_covariate_floors_skill.csv 2>/dev/null
cp Data/Processed/value_covariate_floors_full.csv \
   Data/Processed/value_covariate_floors.csv 2>/dev/null

# ----------------------------------------------------------------------------
# 4. SURPLUS
# ----------------------------------------------------------------------------
banner "4. SURPLUS  survival times value, net of the slotted cost"

run "surplus_by_slot"      python3 Code/03_Estimate/Surplus/surplus_by_slot.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --panel Data/Processed/retention_panel.csv \
    --floors Data/Processed/value_covariate_floors.csv

# same surplus crossed by position: one surplus-by-pick curve per position.
# Imports surplus_by_slot, so it sits in the same folder.
run "surplus_by_slot_position" python3 Code/03_Estimate/Surplus/surplus_by_slot_position.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --panel Data/Processed/retention_panel.csv \
    --floors Data/Processed/value_covariate_floors.csv --outdir Data/Processed

run "surplus_by_position"  python3 Code/03_Estimate/Surplus/surplus_by_position.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --panel Data/Processed/retention_panel.csv

run "surplus_concentration" python3 Code/03_Estimate/Surplus/estimate_surplus_concentration.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --panel Data/Processed/retention_panel.csv \
    --floors Data/Processed/value_covariate_floors.csv --outdir Data/Processed

# ----------------------------------------------------------------------------
# 5. VALIDATION
# ----------------------------------------------------------------------------
banner "5. VALIDATION  does the advice pay, out of sample?"

# realized second contracts: the outside referee neither model saw
run "pick_validation"      python3 Code/03_Estimate/Validation/estimate_pick_validation.py \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --surplus-slot Data/Processed/surplus_by_slot.csv \
    --max-draft-year 2018 --outdir Data/Processed

# leave-one-cohort-out backtest of the trade-down rule
run "draft_backtest"       python3 Code/03_Estimate/Validation/estimate_draft_backtest.py \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --cap-dollars 255e6 --outdir Data/Processed

# why quarterbacks are worth so much: rule out scarcity, then production
run "qb_premium"           python3 Code/03_Estimate/Validation/estimate_qb_premium.py \
    --value-index Data/Raw/positional_value_index.csv \
    --skill-floors Data/Processed/value_covariate_floors_skill.csv \
    --outdir Data/Processed

# ----------------------------------------------------------------------------
# 6. CONTRACT LIFE CYCLE
# ----------------------------------------------------------------------------
banner "6. MARKOV  rookie deal, second deal, or out of the league"

run "markov_contracts"     python3 Code/03_Estimate/Markov/estimate_markov_contracts.py \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --min-cohort 2011 --max-cohort 2018 --outdir Data/Processed

# per-season transitions, occupancy, promotion hazard, by-position and pick-grid.
# Imports estimate_markov_contracts (same folder); SAME plain panel and cohort
# window so its numbers reconcile with the fundamental matrix.
run "markov_dynamics"      python3 Code/03_Estimate/Markov/markov_dynamics.py \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --min-cohort 2011 --max-cohort 2018 \
    --by-position --pick-grid --outdir Data/Processed

run "two_contract_surplus" python3 Code/03_Estimate/Markov/estimate_two_contract_surplus.py \
    --fundamental Data/Processed/markov_fundamental_by_pick.csv \
    --floors Data/Processed/value_covariate_floors.csv \
    --person-year Data/Processed/multi_cohort_person_year.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --cmarket both --outdir Data/Processed

run "pay_vs_production"    python3 Code/03_Estimate/Markov/estimate_pay_vs_production.py \
    --skill-panel Data/Processed/multi_cohort_prod_skill_person_year.csv \
    --def-panel Data/Processed/defensive_person_year.csv \
    --retention Data/Processed/retention_panel.csv \
    --contracts Data/Raw/contracts/nflverse_contracts.csv \
    --sample both --bins 5 --outdir Data/Processed

# ----------------------------------------------------------------------------
# 7. R SURVIVAL ANALYSIS
# ----------------------------------------------------------------------------
banner "7. R  Kaplan-Meier, Nelson-Aalen, Cox, discrete-time hazard"

if command -v Rscript > /dev/null 2>&1; then
    # this one first: it writes duration_table.csv, which the others read
    run "R_survival_analysis" Rscript Code/R/Survival/NFLSurvivalAnalysis.R
    run "R_cox_model"         Rscript Code/R/Survival/NFLCoxModel.R
    run "R_discrete_hazard"   Rscript Code/R/Survival/NFLDiscreteHazard.R
    run "R_college_stats"     Rscript Code/R/Survival/NFLcollegestats.R
    run "R_nelson_aalen"      Rscript Code/R/Survival/nelson_aalen_new.R
else
    echo "  Rscript not found on this machine; skipping the R steps."
    echo "  The R code is in Code/R/ and the results it produces are already"
    echo "  present in Data/Processed/ and Figures/."
fi

# ----------------------------------------------------------------------------
# 8. FIGURES
# ----------------------------------------------------------------------------
banner "8. FIGURES  every PDF in the paper"

run "figures_main"         python3 Code/04_Figures/make_figs.py
run "figures_p6"           python3 Code/04_Figures/make_figs_p6.py
run "figures_p7"           python3 Code/04_Figures/make_figs_p7.py \
    --datadir Data/Processed --outdir Figures --strict
run "figures_pick_value"   python3 Code/04_Figures/make_pick_value_fig.py

run "applications_figures"  python3 Code/03_Estimate/Surplus/estimate_applications.py \
    --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
    --surplus-slot Data/Processed/surplus_by_slot.csv \
    --surplus-pos Data/Processed/surplus_by_position.csv \
    --curse Data/Processed/curse_by_position.csv --outdir Figures

if command -v Rscript > /dev/null 2>&1; then
    run "R_fig_curse"          Rscript Code/R/Figures/fig_curse_by_position.R
    run "R_fig_production"     Rscript Code/R/Figures/fig_production_robustness.R
    run "R_fig_value_floor"    Rscript Code/R/Figures/fig_value_floor_vs_market.R
    run "R_fig_value_pick"     Rscript Code/R/Figures/fig_value_pick_coef.R
    run "R_fig_surplus_slot"   Rscript Code/R/Figures/surplus_by_slot_figure.R
    run "R_fig_presentation"   Rscript Code/R/Figures/presentation_figures.R
fi

# ----------------------------------------------------------------------------
# 9. SORT THE FIGURES INTO SUBFOLDERS
# ----------------------------------------------------------------------------
banner "9. ORGANISE  sort figures by topic"

# Figures are written flat, then filed here. Doing it this way keeps every
# figure script simple and puts the filing rule in one visible place.
mkdir -p Figures/Duration Figures/Value Figures/Surplus \
         Figures/Validation Figures/Markov Figures/Diagnostics

file_fig() {   # file_fig <subfolder> <pattern>
    for f in Figures/$2; do
        [ -f "$f" ] && mv "$f" "Figures/$1/" 2>/dev/null
    done
}

# career length and model comparison
for p in "fig7_spec_forest.pdf" "fig7_baseline_hazard.pdf" "fig7_life_table.pdf" \
         "fig7_benchmark.pdf" "fig7_auc_by_time.pdf" "km_*.pdf" "nelson_aalen*.pdf" \
         "cox_*.pdf" "dth_*.pdf" "weibull_*.pdf" "round_hr_*.pdf" \
         "spec_comparison*.pdf" "model_comparison*.pdf" "baseline_hazard*.pdf" \
         "fig_auc*.pdf" "fig_survival_profiles.pdf" "fig_bust_timeline.pdf" \
         "fig7_benchmark_sweep.pdf" "fig_life_table.pdf"; do
    file_fig Duration "$p"
done

# what players are worth
for p in "fig7_value_floors.pdf" "fig7_quantile_fan.pdf" "fig7_pick_path.pdf" \
         "value_*.pdf" "fig_quantile_floors.pdf" "fig_pick_path.pdf"; do
    file_fig Value "$p"
done

# surplus and the loser's curse
for p in "fig7_surplus_slot.pdf" "fig7_curse_position.pdf" "fig7_concentration.pdf" \
         "fig7_two_contract.pdf" "surplus_*.pdf" "curse_*.pdf" "fig_pick_value.pdf" \
         "fig_draft_strategy.pdf" "fig_concentration.pdf" "fig_lorenz.pdf" \
         "fig7_surplus_slot_position.pdf"; do
    file_fig Surplus "$p"
done

# does the advice pay
for p in "fig7_realized_surplus.pdf" "fig7_backtest.pdf" "fig7_qb_scarcity.pdf" \
         "fig_realized_surplus.pdf" "fig_backtest_efficiency.pdf" \
         "fig_cox_vs_logit.pdf" "fig_qb_scarcity.pdf"; do
    file_fig Validation "$p"
done

# the contract life cycle
for p in "fig7_markov_diagram.pdf" "fig7_fundamental.pdf" \
         "fig7_pay_production.pdf" "fig7_pay_interaction.pdf" \
         "fig7_markov_pick_grid.pdf" "fig7_markov_by_position.pdf"; do
    file_fig Markov "$p"
done

# data quality and model diagnostics
for p in "fig_missingness.pdf" "fig_calibration.pdf" "fig_brier.pdf" \
         "draft_cluster*.pdf" "draft_position*.pdf" "performance_exit*.pdf" \
         "timevarying_*.pdf" "production_robustness.pdf"; do
    file_fig Diagnostics "$p"
done

for d in Duration Value Surplus Validation Markov Diagnostics; do
    n=$(ls Figures/$d 2>/dev/null | wc -l | tr -d ' ')
    printf "  %-14s %3s figures\n" "$d" "$n"
done
n=$(ls Figures/*.pdf 2>/dev/null | wc -l | tr -d ' ')
printf "  %-14s %3s figures (add a rule above to file these)\n" "unsorted" "$n"

# move the text summaries out of the data folder
mv Data/Processed/*_summary_*.txt Output/Summaries/ 2>/dev/null
mv Data/Processed/multi_cohort_summary.txt Output/Summaries/ 2>/dev/null

# ----------------------------------------------------------------------------
# 10. REPORT
# ----------------------------------------------------------------------------
END=$(date +%s)
MINS=$(( (END - START) / 60 ))
SECS=$(( (END - START) % 60 ))

banner "PIPELINE COMPLETE"
echo "  steps run     : $STEPS"
echo "  steps failed  : $FAILED"
echo "  elapsed       : ${MINS}m ${SECS}s"
echo "  logs          : $LOGDIR/"
if [ "$FAILED" -gt 0 ]; then
    echo ""
    echo "  Failed steps:"
    printf "$FAILED_LIST\n"
    echo ""
    echo "  A failure early in the pipeline usually causes the ones after it,"
    echo "  so read the first log in the list before the rest."
fi
echo "============================================================"

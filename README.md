# Pricing the Gridiron: NFL Draft Mispricing and Player Value

This is my MSBA capstone project at the University of Central Florida, written under
Dr. Harry Paarsch. It asks whether the price teams pay to move up in the NFL draft is
worth what those picks actually give back.

The short answer is no. Where a player is drafted predicts how long his career lasts,
well beyond anything a team could see on draft day, and the expected surplus from a
pick peaks somewhere in the middle of the first two rounds rather than at the top.

The full writeup is in [Papers/Paper.pdf](Papers/Paper.pdf).

## What I found

The main estimate is an odds ratio of 1.542 on draft position. A player one standard
deviation later in the draft, which is about seventy spots, has roughly one and a half
times the odds of being out of the league after any given season. That holds after
controlling for position, conference, combine testing, rookie and in-season cap share,
snap share, injuries, team quality, and on-field production.

Other results worth pulling out:

- The effect survives production controls on both sides of the ball, 1.275 for
  offensive skill players and 1.273 for defenders.
- Combine numbers do not predict anything once you know the pick. Teams already price
  the forty time into where they draft a player.
- Expected surplus is highest for picks 17 through 48, not for the top of the draft.
- A Cox model gives 1.533, close enough to the logit that the result is not an artifact
  of how I set up the hazard.
- Quarterback is the one position where the value justifies an early pick, and that
  comes from how hard quarterbacks are to replace rather than from how few there are.

## How it works

There are two models.

The first is a discrete-time logit hazard model of how long a career lasts.
The panel is 30,046 person-seasons covering 5,350 players drafted between 2000 and
2020, censored at the 2025 season. I estimate eleven specifications, starting from just
draft position and building up to models with full production controls.

The second is a value floor from quantile regression on cap share. Since the cap is
binding, what a team is willing to pay for a player puts a floor under what the team
thinks he is worth. Running that across quantiles by position gives a lower bound on
value.

Multiplying survival by the value floor and subtracting the slotted rookie cost gives
expected surplus by draft slot, which is what the whole thing is built toward.

For validation I ran a leave-one-cohort-out backtest, a three-state Markov model of the
contract cycle, and a comparison against a generalized additive model, a random forest,
and a gradient boosted tree. All four models land within 0.005 AUC of each other, so
the flexible models buy nothing here and the interpretable one is free.

## Running it

Install the dependencies and run the shell script from the project root.

```bash
pip3 install --user pandas numpy scikit-learn matplotlib scipy lifelines pyarrow
# in R: install.packages(c("survival", "ggplot2"))

bash DoWork.sh
```

The script decompresses the raw data, builds the panels, runs every
model, and writes every figure. It takes about four minutes on my laptop. Each step
prints either ok or FAILED along with the path to its log, so a failure is easy to
trace.

To rebuild the paper:

```bash
cd Papers
pdflatex Paper.tex && bibtex Paper && pdflatex Paper.tex && pdflatex Paper.tex
```

## What is in here

```
Code/01_Collect/   scripts that pulled the raw data
Code/02_Build/     builds the person-year panels
Code/03_Estimate/  Duration, Value, Surplus, Markov, Validation
Code/04_Figures/   figure scripts
Code/R/            Kaplan-Meier, Nelson-Aalen, Cox, discrete hazard
Figures/           generated figures, sorted by topic
Papers/            Paper.tex, Appendices.tex, Paper.pdf
DoWork.sh          runs the whole pipeline
```

## Data

The raw data is in the repo so the pipeline runs from a fresh clone without needing
network access. I gzipped the CSVs because a few of them are too large for GitHub
otherwise, and the first stage of DoWork.sh unpacks them. Nothing else is needed.

The data comes from nflverse, Pro Football Reference, and College Football Data. The
scripts in Code/01_Collect show how I pulled it, and the data appendix in the paper
walks through how each raw file becomes a variable in the model.

## A few things I had to fix along the way

I am listing these because they changed the results and they were not obvious.

I originally used contemporaneous production as a control, which pushed the tree model
AUC up to 0.80 against 0.73 for the logit. That gap was leakage, not the trees being
better. Once I lagged production everything came back to about 0.72.

The offensive and defensive models were not carrying the same controls, which made the
fact that they gave nearly the same answer look more impressive than it was. I now
report both, matched and unmatched.

Snap counts only go back to 2012 and injury reports to 2009, so any specification using
them is restricted by draft cohort rather than by season. Filtering on season would have
cut off the early years of players drafted before the cutoff while keeping their later
years, which breaks the duration model.

## License

The code and writeup are MIT licensed. The data belongs to the sources listed above and
is subject to their terms, not mine.

---

Ethan Young, [LinkedIn](https://www.linkedin.com/in/ethan-zchry-young)

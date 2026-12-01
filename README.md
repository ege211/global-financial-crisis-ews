# Global Financial Crisis Early Warning System
### Independent High-School Student Quantitative Research Project

**Author:** Ege Umut Can  
**School:** FMV Işık High School, Istanbul (Class of 2027)  
**Academic Level:** High School Student Research Project  

> **Research Question:** Can macro-financial indicators provide useful early warning signals of systemic banking crises?

An independent quantitative macro-finance research project evaluating linear and machine-learning early warning systems (EWS) for systemic banking crises across a panel of 76 economies from 1990 to 2025.

The project trains only on earlier years and tests on the following year (an expanding-window design). It compares logistic regression with random forests and reports how many crises each model caught, how rare crises are in the data, and why the results do not carry over from one period to another.

---

![Crisis onsets by year, crises flagged a year ahead, and false alarms](results/figures/crises_caught_by_year.png)

**In short:** across 76 countries and 19 banking-crisis onsets (test years 2000 to 2008, predicting onsets one year later, 2001 to 2009), adding two more variables raised the crises flagged a year ahead from 4 to 9, but all 9 were crises that began in 2008 (the 2007 test year), the model gave 187 false alarms, and it caught none of the 4 crises that began in other years. Details below in Key Findings and Limitations.

---

## Student Note: What Led Me to Build This and What the Data Actually Taught Me

### 1. The Spark: Why I Didn't Trust Online Tutorials
I got interested in this after reading about the 2008 crash. What confused me was simple: if this crisis shook the entire world economy, why did standard forecasting tools completely miss it? When I looked up tutorials and GitHub repos about "predicting financial crises with machine learning," almost all of them claimed 95% to 99% accuracy. That immediately felt off to me. Predicting a rare banking crisis isn't like classifying pictures of cats and dogs. When I inspected their code, I saw they were basically letting the model peek into the future by shuffling years randomly and training on 2009 data to "predict" 2007. I wanted to build an end-to-end framework from scratch to see what happens when the computer is strictly forbidden from cheating.

### 2. The 97% Trap (Finding a Needle in a Haystack)
The first shock came when I assembled the actual ground-truth data from the World Bank and the IMF. Across 76 economies evaluated over nine years (684 country-years), there were only 19 actual crisis onsets. That’s less than 3%. When I ran my very first basic model, my screen showed 97.2% accuracy. For about ten seconds, I thought I was a genius. Then I looked at the confusion matrix: the model was simply guessing "no crisis" for every single country, every single year. It got an "A" on paper while being 100% useless in the real world. That was my first big lesson: standard accuracy is a complete trap when you are looking for rare disasters. I had to throw it out and focus entirely on precision, recall, and the real cost of missing a crisis.

### 3. The "No Time-Travel" Rule
Stopping the computer from cheating across time was the hardest engineering challenge in the project. In regular school coding projects, you just shuffle the data and split it 80/20. But in economics, that’s time travel. You can’t use what happened in Spain in 2008 to guess what happened in 2004. I had to build an expanding-window pipeline where the model only learns from past years to forecast the single next year. Even basic steps like filling in missing numbers or scaling features had to be calculated strictly on past data before touching the test year. It took weeks of debugging and 80 automated unit tests to build that wall, but it ensured every single test prediction was honest.

### 4. What the Data Actually Told Me (The 2007 Reality Check)
When I added private debt and current account deficits into the model, the pooled numbers looked like a massive win at first. The detection rate jumped from 21% to 47.37%, catching 9 out of 19 crises. But when I audited the results year by year, I got a sobering reality check. Out of the 19 crises in the test period, 15 happened in one single year: right before the 2008 crash. In that specific wave (countries like Spain, Ireland, and Iceland that borrowed way too much), my model did well—catching 9 out of 15. But across all the other eight years combined, there were 4 other crises (like the UK or Uruguay), and my model caught exactly zero of them. Outside 2007, its performance was literally worse than flipping a coin (ROC-AUC = 0.2301).

### 5. My Main Takeaway
At first, seeing the model fail outside 2007 felt disappointing. But digging into the history showed me why: my model was specifically tracking domestic debt bubbles and trade deficits. It had no way of seeing bank runs like Northern Rock in the UK or money fleeing Uruguay. That taught me what data science in economics actually is. An early warning model is not an all-knowing crystal ball; it is more like a smoke detector calibrated to smell one specific type of fire. Admitting what my model couldn't do wasn't a failure. It was the most useful finding of the whole project.

---

## Research Question

Systemic banking crises generate protracted contractions in output, employment, and fiscal stability. This project investigates:

1. **Balance-Sheet Information Content:** Does augmenting standard macroeconomic flow indicators (real GDP growth, inflation, international reserves) with balance-sheet leverage (private credit to GDP) and external imbalances (current account to GDP) improve out-of-sample crisis discrimination?
2. **Temporal & Regime Generalizability:** Is any observed predictive advantage of the extended specification temporally stable across historical epochs, or is it an empirical artifact of performance gains concentrated within a single macro-financial crisis cluster (specifically, the 2007 to 2008 Global Financial Crisis)?

---

## Why This Matters

Early warning systems for financial crises often suffer from two major methodological flaws in the applied machine learning literature:
- **Look-Ahead Leakage:** Standard randomized $k$-fold cross-validation or whole-sample preprocessing allows future crisis volatility and post-crisis macroeconomic fallout to contaminate past training sets, creating an illusion of high predictive accuracy that fails in prospective real-time testing.
- **The Fallacy of Pooled Metrics:** Aggregate pooled out-of-sample metrics can disguise complete non-generalizability when positive events cluster in a single historical shock wave, leading researchers to mistake episode-specific vulnerability detection for a universal early warning signal.

This project addresses these challenges by enforcing a strict expanding-window temporal validation protocol with train-only preprocessing, cost-sensitive rare-event weighting, and granular fold-by-fold failure diagnostics.

---

## Data

The analysis uses two public multilateral sources:

- **World Bank World Development Indicators (WDI):** Annual panel of macroeconomic and financial indicators covering 1990 to 2025 across 76 economies ($N = 2,736$ country-years).
- **IMF Systemic Banking Crises Database (Laeven & Valencia, 2026, IMF WP/26/94):** The source of the crisis dates. It lists non-borderline systemic banking crises, which require significant financial distress and substantial policy intervention.

### Country Universe
An objective, balanced panel of **76 World Bank member economies** spanning 28 advanced economies and 48 emerging and developing economies with continuous historical coverage from 1990 through 2025.

---

## Methodology

- **Supervised Target:** One-year-ahead forward crisis onset ($y_{c,t} = 1$ if a systemic crisis begins in country $c$ at calendar year $t+1$; $0$ otherwise). Predictors are measured strictly at year $t$, eliminating contemporaneous information leakage.
- **Validation Architecture:** Nine sequential expanding-window temporal test folds ($T = 2000, \dots, 2008$). Models train strictly on historical data $[1990, T-1]$ and generate out-of-sample predictions on test fold $T$ across all 76 countries ($N = 684$ evaluated out-of-sample country-years, containing 19 forward crisis onsets).
- **Leak-Free Preprocessing:** Missing-value median imputation and z-score feature standardization are fitted strictly on training partition $[1990, T-1]$ and applied forward to test year $T$.
- **Model Classes:**
  - *Baseline Logistic Regression (4 variables):* Macroeconomic flows (`gdp_growth`, `inflation`, `reserves_usd`, `reserves_usd_yoy_pct_change`).
  - *Extended Logistic Regression (6 variables):* Adds banking leverage (`private_credit_pct_gdp`) and external financing balance (`current_account_pct_gdp`).
  - *Baseline & Extended Random Forests (100 balanced bootstrap trees, depth $d=4$):* Non-linear benchmark comparators.
- **Rare-Event Handling:** Cost-sensitive class weighting inversely proportional to training frequencies, combined with multi-metric evaluation focusing on Precision-Recall Area Under the Curve (PR-AUC), ROC-AUC, Recall, Precision, and Brier calibration scores.

---

## Key Findings

Across 684 pooled out-of-sample evaluations ($N_{\text{crisis}} = 19$, unconditional prevalence = $2.78\%$), the four models gave the following results:

| Model Architecture | Predictors | Pooled PR-AUC | Pooled ROC-AUC | Recall ($\tau=0.50$) | Precision ($\tau=0.50$) | Brier Score | False Alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Logistic Regression** | 4 flows | 0.0278 | 0.5106 | 21.05% ($4/19$) | 1.89% ($4/212$) | 0.2512 | 208 |
| **Baseline Random Forest** | 4 flows | 0.0256 | 0.4712 | 21.05% ($4/19$) | 2.42% ($4/165$) | 0.1524 | 161 |
| **Extended Logistic Regression** | **6 vars** | **0.0344** | **0.5734** | **47.37%** ($9/19$) | **4.59%** ($9/196$) | 0.2482 | 187 |
| **Extended Random Forest** | 6 vars | 0.0274 | 0.4715 | 10.53% ($2/19$) | 1.61% ($2/124$) | **0.1347** | **122** |

### Temporal Breakdown of Extended Logistic Regression

| Temporal Slice | Scope | Folds | Observations | Crises ($N_{\text{pos}}$) | PR-AUC | ROC-AUC | Recall ($\tau=0.50$) | Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled Out-of-Sample** | All Test Years (2000–2008) | 9 | 684 | 19 | **0.0344** | **0.5734** | **47.37%** ($9/19$) | 4.59% |
| **2007 Pre-GFC Fold** | Test Year 2007 ($t \to 2008$) | 1 | 76 | 15 | **0.2647** | **0.6470** | **60.00%** ($9/15$) | **31.03%** |
| **Excluding 2007 Fold** | Folds 2000–2006, 2008 | 8 | 608 | 4 | **0.0051** | **0.2301** | **0.00%** ($0/4$) | **0.00%** |

![Phase 7 Performance Synthesis](results/figures/phase7_performance_synthesis.png)

---

## Main Result

> **"The observed predictive advantage of the extended specification is concentrated in the 2007 pre-GFC evaluation fold and appears to reflect a particular macro-financial configuration rather than a broadly generalizable crisis signal."**

---

## Why the Result Is Interesting

The main point of this project is not that a model "predicted the financial crisis." It reports three results, including where the model failed:

1. **Credit and Current-Account Data Helped Before 2008:** Adding private credit depth and current account balances more than doubled out-of-sample recall (from 21.05% to 47.37%) and improved PR-AUC by +23.7% over a flow-only baseline, catching pre-GFC vulnerabilities in Spain, Ireland, Iceland, Greece, and Portugal.
2. **The Predictive Advantage Is Regime-Dependent:** In the 2007 fold, where 15 of the 19 pooled crisis events clustered (78.9%), the extended model detected 9 of 15 crises (60.0% Recall). However, outside 2007, the model caught **0 of 4 crises** (0.0% Recall) and experienced an observed ranking inversion (ROC-AUC = 0.2301). The model identifies credit-boom and external-deficit archetypes, but cannot generalize to idiosyncratic or sovereign shocks (Uruguay 2002, Dominican Republic 2003, United Kingdom 2007, Nigeria 2009).
3. **Random Forests Did Not Beat Logistic Regression:** While Random Forests achieve lower squared error (Brier score = 0.1347), they do so via extreme probability compression toward the 2.78% base rate, missing 17 of 19 crisis events. Linear logistic regression with cost-sensitive loss weighting lets predicted risk rise during credit expansions, which gave a higher crisis catch rate.

---

## Repository Structure

```text
├── config/                  # Immutable experiment and profile specifications
│   ├── expanded_research.yaml   # 76-country panel configuration (Phases 4–7)
│   ├── variables.yaml           # WDI indicator definitions and transformation rules
│   └── countries.yaml           # ISO-3 country definitions
├── data/
│   ├── raw/                 # Versioned WDI downloads and IMF WP/26/94 extracts
│   ├── interim/             # Standardized panel extracts
│   └── processed/           # Modeling panels with forward target labels
├── paper/                   # Research documentation and academic paper
│   ├── RESEARCH_PAPER.md        # Comprehensive academic research paper
│   ├── crisis_definition.md     # Mathematical & systemic crisis taxonomy
│   ├── data_dictionary.md       # Indicator definitions and transformations
│   ├── data_sources.md          # Primary data sources & retrieval methodology
│   └── methodology.md           # Econometric and machine learning methodology
├── results/
│   ├── figures/             # Performance visualizations
│   └── tables/              # Out-of-sample metrics and coefficient tables
├── src/crisis_ews/          # Modular Python scientific package
│   ├── data/                # WDI API client and panel builders
│   ├── evaluation/          # Expanding-window validation, metrics, synthesis
│   ├── features/            # Preprocessing and transformations
│   ├── labels/              # Forward target construction and IMF database parser
│   └── models/              # Cost-sensitive logistic regression & random forests
├── tests/                   # 80 automated unit and integration tests (pytest)
└── pyproject.toml           # Standardized Python package configuration
```

---

## Reproducibility

The code can be run from source with standard Python tools.

```bash
# 1. Clone repository and enter workspace
git clone https://github.com/ege211/global-financial-crisis-ews.git
cd global-financial-crisis-ews

# 2. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# 3. Execute full research synthesis pipeline
python -m crisis_ews.cli run-final-synthesis

# 4. Execute automated test suite (80 passed tests)
pytest -v

# 5. Verify code quality and formatting
ruff check .
```

---

## Research Paper

For the complete academic research paper detailing the econometric derivation, literature context, three-layer mechanism architecture, parameter estimates, and empirical findings, see:

📄 **[`paper/RESEARCH_PAPER.md`](paper/RESEARCH_PAPER.md)**

Methodology & Data Documentation:
- **[`paper/methodology.md`](paper/methodology.md):** Econometric specifications, expanding-window evaluation, and metric definitions.
- **[`paper/crisis_definition.md`](paper/crisis_definition.md):** Systemic crisis identification and forward-looking forecast horizon construction.
- **[`paper/data_sources.md`](paper/data_sources.md):** World Development Indicators (WDI) and IMF macro-historical database provenance.

---

## Limitations

1. **Rare-Event Small Sample:** The evaluation sample contains only 19 crisis events across nine years, with only 4 events outside 2007.
2. **Historical Cutoff:** Evaluation terminates at 2008; post-2010 panel contains zero positive holdout events in this sample.
3. **Data Revisions:** Uses revised historical World Bank data rather than real-time publication vintages.
4. **Omission of Interbank Wholesale Data:** Macro aggregates cannot capture off-balance-sheet vehicles or cross-border interbank contagion (e.g., German/Swiss bank exposures to US subprime).
5. **Annual Granularity:** Cannot capture rapid intra-year liquidity freezes unfolding over days or weeks.
6. **False Alarm Burden:** At $\tau = 0.50$, the primary model generates 187 false alarms (precision 4.59%), carrying substantial policy costs.
7. **Observational / Non-Causal:** Parameters reflect historical associations, not structural policy multipliers.
8. **Research Baseline:** The framework is an empirical research baseline, not an operational central bank surveillance system.

---

## License

This project is licensed under the [MIT License](LICENSE).
---

## Research Methodology & Transparency Note
As an independent 12th-grade student researcher, I designed the research question, collected macroeconomic indicators from the World Bank and IMF crisis chronologies, and implemented the early warning models in Python. I used AI coding assistants to assist with data pipeline construction, testing scripts, and drafting documentation. All final empirical interpretations and conclusions are my own.


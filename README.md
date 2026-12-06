# CAPA Framework: Synthetic Simulation & Empirical OULAD Evaluation Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24905026.svg)](https://doi.org/10.5281/zenodo.24905026)

Reproducible research code accompanying:

> **A Causal Self-Supervised Framework for Corrective and Preventive Student Support Using LMS Data: Proposal, OULAD Benchmark and Synthetic Evaluation**
> Preet Kamal, Azween Abdullah, Daniel Arockiam, and Shahnoor Ahmed Laskar

> **Important Epistemic Boundary**
> - **OULAD results** (`results/oulad/`) reflect real student clickstreams from the public Open University Learning Analytics Dataset (CC BY 4.0) after removing enrolments unregistered prior to day 28 (`5,040` of `32,593` enrolments removed, leaving `27,553` active enrolments across `24,849` unique students).
> - **Synthetic results** (`results/synthetic/`) are controlled **simulations, not empirical evidence** of educational effectiveness. They evaluate estimator behaviour, confounding bias, and action-ranking mechanics under known generative assumptions.

---

## Repository Structure

```text
src/
├── generate_data.py        # Synthetic cohort generator (N = 6,000, 8 weeks, 8% gaps, latent U)
├── oulad_loader.py         # OULAD dataset profiler (Table 4) & day-28 unregistration preprocessor
├── track_a.py              # Track A predictive benchmark across 10 seeds (42..51), weeks 2/4/6/8
├── run_oulad_track_a.py    # Empirical OULAD Track A runner (student-disjoint 70/30 split)
├── bootstrap_oulad.py      # Student-clustered paired bootstrap 95% CIs (B = 2,000)
├── track_b.py              # Track B causal estimators (Naive, OR, IPW, cross-fitted AIPW, Oracle PS) & policy ranking
├── visualize.py            # Generates 600 DPI PNG + SVG data plots (Figures 4 and 6)
├── visualize_oulad.py      # Generates 600 DPI PNG + SVG OULAD curves (Figure 5)
└── render_mermaid.py       # Renders Mermaid architecture/DAG/evaluation/pipeline diagrams (Figures 1, 2, 3, 7)

results/
├── oulad/                  # Empirical OULAD summary counts, Track A metrics, & bootstrap 95% CIs
└── synthetic/              # Synthetic cohort summary, Track A, Track B (+ diagnostics), & policy values

figures/
└── publication/            # High-resolution PNG & vector SVG outputs (Figures 1–7)
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
# Optional for regenerating Mermaid diagrams locally via render_mermaid.py:
playwright install chromium
```

### 2. Synthetic Cohort & Benchmarks (Simulation, Not Evidence)
```bash
python src/generate_data.py        # Fixed seed=42 -> data/synthetic/ & results/synthetic/dataset_summary.csv
python src/track_a.py              # 10 seeds [42..51] -> results/synthetic/trackA_*.csv
python src/track_b.py              # Base seed=101, gamma in {0,0.5,1,1.5,2}, 6 reps each -> results/synthetic/trackB_*.csv & policy_*.csv
```

### 3. Empirical OULAD Track A Benchmark (CC BY 4.0)
Download the official OULAD release from the UCI Machine Learning Repository (`doi:10.1038/sdata.2017.171`, UCI ID `349`) and extract the 7 CSV files into `data/oulad/raw/`. Then run:
```bash
python src/oulad_loader.py         # Computes Table 4 summary & applies day-28 unregistration filter (27,553 remaining)
python src/run_oulad_track_a.py    # Runs 10-seed evaluation -> results/oulad/oulad_trackA_*.csv
python src/bootstrap_oulad.py      # Runs B=2,000 student-clustered bootstrap CIs -> results/oulad/oulad_bootstrap_ci.csv
```

### 4. Publication Figures
```bash
python src/visualize.py            # Data plots: Figure 4 & Figure 6
python src/visualize_oulad.py      # OULAD plot: Figure 5
python src/render_mermaid.py       # Mermaid architecture, DAG, evaluation, pipeline: Figures 1, 2, 3, 7
```

---

## Random Seeds
- **Synthetic Cohort Generation**: `seed = 42`
- **Track A Evaluation Seeds**: `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]`
- **Track B Confounding Sweep**: `rep_seed = 101 + int(gamma * 100) + rep` (`rep` in `0..5` per $\gamma$)
- **OULAD Student-Clustered Bootstrap**: `boot_seed = 2026` (`B = 2,000` cluster resamples)

## Licence
- Code in `src/`: **MIT License** (see `LICENSE`).
- OULAD dataset is distributed separately by the Open University under **CC BY 4.0** (`doi:10.1038/sdata.2017.171`).

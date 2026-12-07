# Social Media and Student Academic Performance

[English](README-EN.md) | [Azərbaycanca](README-AZ.md)

A machine learning project that studies how social media usage relates to students' academic
performance, using two survey datasets.

## Datasets

Both datasets are survey data collected from students. They have different questions and different
targets, so we analyse each one separately and then compare the findings. Original files live in
`data/raw/` and are never modified.

### 1. Dhaka productivity survey (`data/raw/dhaka_productivity_survey/`)

| | |
|---|---|
| Source | Mendeley Data, DOI 10.17632/zv45t3hx2r.1 (Ahmmed and Ahmed, 2025) |
| Data | `Social_Media_Impact_OnStudents.csv`: 1501 rows, 19 columns |
| Documentation | `Description of Variable .docx`, `Questionaries.docx` |
| Content | Students in Dhaka, Bangladesh. Time on social media, use during study, focus, procrastination, notifications, multitasking and similar habits, all answered on a scale (Rarely to Always, Not at all to Significantly) |
| Targets | `AcademicImpact` and `ProductivityImpact`: how much students *feel* social media affects them |

Known issues:
- Only 369 of the 1501 rows are unique, about 75% are exact duplicates. If they are not handled,
  models look far better than they are (about 98% accuracy with a random split, about 53% when
  duplicates are kept together).
- Values have stray spaces (for example `"Male "`), 6 rows contain question text instead of an
  answer, and 3 values are missing.
- Some column names differ from the variable description document.
- There is no real GPA, only the students' own opinion of the impact.

### 2. ODDEA GPA survey (`data/raw/oddea_gpa_survey/`)

| | |
|---|---|
| Source | ODDEA project survey (HORIZON-MSCA-2021-SE-01-01, ID 101086381). Public source and licence still to be confirmed |
| Data | `Data_.xlsx`: 158 rows, 56 columns (sheet `Form Responses 1`) |
| Documentation | `Questionnaire.pdf` |
| Content | International Business students. Platforms used, daily time on social media, times of day, devices, year of study, age, gender |
| Target | `Latest GPA` in three bands: Above 3.50, 3.00 - 3.50, Below 3.00 |

Known issues:
- Small sample (158) from one major, and 124 of 158 respondents are from Myanmar. Results should
  not be generalised to all students.
- Several columns are constant (for example `Consent`, `Major`) and carry no information.
- Multi-select questions appear twice: as a text column and as one-hot columns.
- A country name is duplicated by whitespace (`Bangladesh`).

## What we will do

1. **Clean** each dataset separately: trim spaces, fix invalid rows, handle missing values, remove
   duplicates. Cleaned data goes to `data/interim/`, model-ready tables to `data/processed/`.
2. **Explore**: distributions, correlations and statistical tests between social media usage and
   the targets.
3. **Model**: predict `AcademicImpact` (Dhaka) and the GPA band (ODDEA). Compare a simple baseline,
   Logistic Regression, Random Forest and gradient boosting. Evaluate without data leakage
   (deduplicated data, repeated stratified cross-validation for the small ODDEA set).
4. **Interpret**: feature importance and SHAP to see which behaviours matter most.
5. **Compare** the two datasets and write up the results and limitations.

## Limitations to keep in mind

- Answers are self-reported, and the relationships we find are associations, not proof of cause.
- Dhaka measures perceived impact, ODDEA measures a GPA band. They are not directly comparable.

## Project structure

```
data/
├── raw/          original files, never edited
│   ├── dhaka_productivity_survey/
│   └── oddea_gpa_survey/
├── interim/      cleaned data (generated)
└── processed/    model-ready data (generated)
```

## Status

Data layout is ready. Cleaning, analysis and modelling are next. Docker setup is planned after that.
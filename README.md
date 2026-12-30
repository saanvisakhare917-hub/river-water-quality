# River Water Quality Classifier

**Live app:** https://saanvi-river-water-quality.streamlit.app

Uses synthetic data only. These are not real findings about any river.

## What it does

The app classifies river water quality from four readings: BOD, dissolved oxygen, pH and nitrates. It has three tabs:

- **Predict:** shows the model's class, the rule-based class and the worst parameters.
- **Explore:** shows yearly trends for a chosen station.
- **About:** explains the method and limitations.

## Run it locally

Deployed with Python 3.12. From the project folder:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `src/generate_data.py` | Creates the synthetic dataset |
| `src/explore_data.py` | Explores the data |
| `src/rules.py` | Rule-based classification |
| `src/baseline.py` | Baseline evaluation |
| `src/train_model.py` | Trains the model |
| `src/evaluate.py` | Evaluates the model |

## Results

Macro F1 on synthetic test data, using stations not seen during training:

| Method | Macro F1 |
|---|---|
| Rule baseline | 0.924 |
| Random Forest | 0.904 |
| Logistic Regression | 0.845 |

## Charts

![Data exploration](reports/exploration.png)

![Model evaluation](reports/evaluation.png)

## Limitations

- The data is synthetic. River names are labels only.
- The classes are a simplified scheme for this project, not an official CPCB classification.
- The labels come from the rules, so the rule baseline has an advantage.
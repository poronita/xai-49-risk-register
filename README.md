# A small AI risk register

**Question:** Can risk checks be tied to numbers instead of opinions?

## Result

![result](figure.png)

| function | check | value | limit | result |
|---|---|---|---|---|
| measure | test accuracy | 0.9301 | 0.95 | review |
| measure | flip rate under noise | 0.021 | 0.02 | review |
| manage | train minus test accuracy | 0.0699 | 0.03 | review |
| map | top feature share | 0.1748 | 0.3 | pass |
| govern | rows in test set | 143.0 | 500.0 | review |

Four of five checks come back as review. The test set is simply too small for the limit set here.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Thresholds are examples. The four headings follow the NIST AI RMF functions loosely and this is not a compliance tool.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.

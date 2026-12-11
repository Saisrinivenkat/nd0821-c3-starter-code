# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
Random forest classifier (scikit-learn `RandomForestClassifier`, `random_state=42`, default hyperparameters) that predicts whether an individual's annual salary is `>50K` or `<=50K`. Categorical features are one-hot encoded (`OneHotEncoder(handle_unknown="ignore")`) and the label is binarized with `LabelBinarizer`. Artifacts in `model/`: `model.joblib`, `encoder.joblib`, `lb.joblib`. Version: 1.0. Built with scikit-learn 1.7.2.

## Intended Use
Educational demonstration of deploying an ML model as a REST API (FastAPI). It is intended to estimate income bracket from census-style demographic data. It is not intended for credit, employment, housing, or other decisions about individuals.

## Training Data
UCI Adult (census income) dataset, `data/census.csv`: 32,561 rows, 14 features plus the `salary` label. 80% of rows were used for training (`train_test_split`, `test_size=0.20`, `random_state=42`). Categorical features: workclass, education, marital-status, occupation, relationship, race, sex, native-country. Continuous features: age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week.

## Evaluation Data
The held-out 20% test split from the same file, processed with the training encoder and label binarizer.

## Metrics
Metrics: precision, recall, and F1 (fbeta with beta=1) for the positive class `>50K`.

Overall test set performance:
* Precision: 0.7419
* Recall: 0.6384
* F1: 0.6863

Performance on slices of categorical features is written to `slice_output.txt` by `starter/train_model.py`. Examples:
* workclass = Federal-gov: Precision 0.7971, Recall 0.7857, F1 0.7914
* workclass = Self-emp-not-inc: Precision 0.7064, Recall 0.4904, F1 0.5789
* education = Doctorate: Precision 0.8644, Recall 0.8947, F1 0.8793
* education = HS-grad: Precision 0.6594, Recall 0.4377, F1 0.5261
* marital-status = Never-married: Precision 0.8302, Recall 0.4272, F1 0.5641
* sex = Female: Precision 0.7229, Recall 0.5150, F1 0.6015
* sex = Male: Precision 0.7445, Recall 0.6599, F1 0.6997
* race = Black: Precision 0.7273, Recall 0.6154, F1 0.6667
* race = White: Precision 0.7404, Recall 0.6373, F1 0.6850

Many slices contain very few rows (for example several native-country values), so their scores (0.0 or 1.0) are not statistically reliable.

## Ethical Considerations
* The data reflects historical income patterns in the 1994 US census, which include disparities by sex, race, education, and marital status. The model learns and can reproduce these patterns.
* Performance differs across slices. Recall for female individuals (0.5150) is lower than for male individuals (0.6599), so the model misses more `>50K` cases for women.
* Predictions must not be used to make decisions about individuals.

## Caveats and Recommendations
* Missing values are encoded as `?` and treated as a category, not imputed.
* Some native-country values were split at a space during parsing (for example `Hong` and `South`). Clean the data consistently if it is reused.
* The dataset is from 1994 and does not reflect current incomes or the current population.
* The model is trained with default hyperparameters and has not been tuned. Results may improve with hyperparameter search.
* Monitor slice performance before any further use. Consider rebalancing or fairness-aware methods, and re-check performance when new data arrives.

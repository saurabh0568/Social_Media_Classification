# Social Media Content Classification

A machine-learning project that classifies social-media text into six emotion categories using **TF-IDF** features and two supervised learning algorithms: **Linear Support Vector Machine (Linear SVM)** and **Logistic Regression**.

> **Important use limitation:** The labels `Depression` and `Anxiety` are dataset categories. Model predictions are text-label classifications only; they are not clinical assessments, diagnoses, or mental-health advice.

---

## 1. Project objective

The objective is to build and evaluate a multiclass text-classification pipeline that predicts one of the following labels from a text entry:

- Positive
- Neutral
- Anger
- Depression
- Sadness
- Anxiety

Two linear classifiers are trained with the same TF-IDF configuration and the same stratified train/test split. Their results are compared using accuracy, macro precision, macro recall, macro F1-score, weighted F1-score, class-wise classification reports, and confusion matrices. The model with the highest **macro F1-score** is selected and saved.

## 2. Dataset

### Source

- **Dataset name:** Multiclass Social Media Dataset for Mental Health and Emotion Classification
- **Repository:** [Mendeley Data – Version 2](https://data.mendeley.com/datasets/rw57wvg6z2/2)
- **DOI:** [10.17632/rw57wvg6z2.2](https://doi.org/10.17632/rw57wvg6z2.2)
- **Dataset author shown in the repository citation:** MD Raihan Hossain
- **Dataset licence information:** The dataset's accompanying repository information identifies the licence as CC0-1.0. Check the Mendeley record and included files for the authoritative terms before redistribution.

The notebook uses the ZIP archive downloaded from the dataset record. It expects to find a CSV named `Mental_Health_6Class_Final_Cleaned.csv` inside the archive. The archive used in the saved notebook execution was named `Multiclass Social Media Dataset for Mental Health.zip`.

### Dataset size and columns

The notebook loaded **42,518 rows and 3 columns** from the CSV.

| Column | Description | Use in this project |
|---|---|---|
| `Unnamed: 0` | Index-like column present in the CSV | Not used as a model feature |
| `Text` | Social-media text | Input feature |
| `Emotion` | Emotion category associated with the text | Target label |

The classifier uses only `Text` and `Emotion`.

### Target classes and observed distribution

The following counts were printed by the notebook during dataset exploration, before the text-cleaning step:

| Emotion | Number of records |
|---|---:|
| Positive | 9,766 |
| Neutral | 7,910 |
| Anger | 7,121 |
| Depression | 6,762 |
| Sadness | 6,221 |
| Anxiety | 4,738 |
| **Total** | **42,518** |

The dataset is not perfectly balanced. The notebook therefore uses `class_weight="balanced"` in both classifiers and reports macro-averaged metrics in addition to accuracy and weighted F1.

## 3. Technologies and libraries

- Python
- pandas and NumPy – data loading and manipulation
- scikit-learn – train/test splitting, TF-IDF vectorization, pipelines, classifiers, and evaluation
- Matplotlib and Seaborn – charts and confusion-matrix visualization
- joblib – saving the trained model
- Google Colab – notebook execution and dataset upload

The notebook installs the required packages with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

## 4. Repository contents

A suggested project layout is:

```text
social-media-content-classification/
├── Experiment_9_Social_Media_Classification(1).ipynb
├── README.md
├── data/
│   └── Multiclass Social Media Dataset for Mental Health.zip
└── best_social_media_emotion_classifier.joblib
```

The `data/` directory and saved model are created/added by the user when assembling the project. The notebook itself uses Google Colab's upload widget and extracts the uploaded ZIP into `/content/social_media_dataset`.

## 5. Implementation workflow

### Step 1 – Install and import dependencies

The notebook installs the libraries and imports the modules required for data handling, visualization, text vectorization, model training, evaluation, and model persistence.

A fixed random seed is defined:

```python
RANDOM_STATE = 42
```

This makes the train/test split and estimator settings repeatable under the same data and software environment.

### Step 2 – Upload and extract the dataset

The notebook uses `google.colab.files.upload()` to upload the dataset ZIP archive. It then:

1. Checks that an uploaded ZIP file exists.
2. Creates `/content/social_media_dataset`.
3. Extracts the archive.
4. Searches recursively for a CSV file.
5. Loads the first CSV found using `pandas.read_csv()`.

The notebook stops with a `FileNotFoundError` if no ZIP file or no CSV file is found.

### Step 3 – Inspect the dataset

The notebook checks:

- Dataset columns and shape
- Missing values in `Text` and `Emotion`
- Duplicate `(Text, Emotion)` rows
- Number of records in each emotion class

In the saved notebook run, the original dataset contained 42,518 rows, no missing values in the two required columns, and zero duplicate `Text`/`Emotion` pairs.

### Step 4 – Visualize class distribution

A Seaborn count plot displays the number of examples in each emotion category. This provides a visual check of the class distribution before training.

### Step 5 – Prepare and clean the text

The notebook creates a working DataFrame containing only `Text` and `Emotion`, then performs these operations:

1. Removes rows with missing values in the selected columns using `dropna()`.
2. Converts text values to strings.
3. Converts text to lowercase.
4. Attempts to normalize whitespace and trims leading/trailing whitespace.
5. Removes empty text entries.
6. Removes duplicate `(Text, Emotion)` pairs.
7. Resets the DataFrame index.

The prepared dataset reported by the saved notebook has **42,507 rows and 2 columns**. The notebook therefore has 11 fewer records after preparation than in the original CSV.

**Preprocessing implementation note:** In the uploaded notebook, the whitespace regular expression appears double-escaped (`r"\\s+"`). For standard whitespace collapsing in Python's regex engine, the expression should be `r"\s+"`:

```python
data["Text"] = (
    data["Text"]
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)
```

This correction is recommended if you want to ensure repeated spaces, tabs, and line breaks are normalized as intended. Re-run the notebook after changing it so the reported results correspond to the corrected code.

The notebook intentionally does not remove emotional words: terms that communicate feelings can be important signals for this classification task.

### Step 6 – Separate input and target

```python
X = data["Text"]
y = data["Emotion"]
```

- `X` contains the text that the model learns from.
- `y` contains the corresponding emotion labels.

### Step 7 – Split into training and testing sets

The data is split using an 80:20 ratio. Stratification preserves approximately the same class proportions in both subsets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

The saved notebook run reports:

| Split | Number of samples |
|---|---:|
| Training | 34,005 |
| Testing | 8,502 |
| **Total** | **42,507** |

Both classifiers use this same split, allowing a direct comparison on the same held-out test examples.

### Step 8 – Convert text into TF-IDF features

Machine-learning classifiers require numerical input. `TfidfVectorizer` converts the text into a sparse matrix of TF-IDF features.

The notebook uses these settings:

| Parameter | Value | Purpose |
|---|---|---|
| `ngram_range` | `(1, 2)` | Uses unigrams (single words) and bigrams (two-word sequences) |
| `max_features` | `50000` | Limits the vocabulary to at most 50,000 features |
| `min_df` | `2` | Ignores terms appearing in fewer than 2 documents |
| `max_df` | `0.95` | Ignores terms appearing in more than 95% of documents |
| `sublinear_tf` | `True` | Applies sublinear term-frequency scaling |

The vectorizer is part of a scikit-learn `Pipeline` with each classifier. Consequently, it is fitted on the training text during `pipeline.fit()` and then applied to the test text. This prevents the test set from being used to learn the vocabulary or IDF weights.

### Step 9 – Train the classifiers

The notebook trains two models.

**A. Linear SVM**

```python
LinearSVC(
    class_weight="balanced",
    random_state=42
)
```

A linear Support Vector Machine learns decision boundaries between the six classes in the TF-IDF feature space. It is a common choice for sparse, high-dimensional text representations.

**B. Logistic Regression**

```python
LogisticRegression(
    max_iter=1500,
    class_weight="balanced",
    random_state=42
)
```

Logistic Regression provides a linear multiclass baseline. `max_iter=1500` allows additional optimization iterations, while `class_weight="balanced"` adjusts class weights according to the training distribution.

Each estimator is combined with its own TF-IDF vectorizer in a pipeline:

```python
Pipeline([
    ("tfidf", TfidfVectorizer(**tfidf_settings)),
    ("classifier", classifier)
])
```

Both pipelines are fitted on `X_train` and `y_train`, and predictions are generated for `X_test`.

### Step 10 – Evaluate and compare the models

The notebook calculates:

- **Accuracy:** Overall fraction of correct predictions.
- **Macro precision:** Precision calculated for each class and then averaged equally across classes.
- **Macro recall:** Recall calculated for each class and then averaged equally across classes.
- **Macro F1-score:** F1 calculated for each class and then averaged equally across classes.
- **Weighted F1-score:** Class-wise F1 averaged using each class's support as its weight.

Macro F1 is used as the model-selection metric because it gives each emotion class equal importance rather than allowing larger classes to dominate the average.

The notebook also generates:

1. A grouped bar chart comparing the two models across the five aggregate metrics.
2. A classification report for each model, with class-wise precision, recall, F1-score, and support.
3. A confusion matrix for each model, showing correct and incorrect class predictions.

### Step 11 – Select the best model

The comparison table is sorted in descending order by `Macro F1`. The first model in the sorted table is selected as the best model.

In the saved execution, **Linear SVM** achieved the higher macro F1-score and was selected.

### Step 12 – Predict new text

The selected pipeline is used to classify new text examples. The notebook includes four demonstration sentences and prints the predicted emotion for each.

Example predictions recorded in the notebook:

| Example text | Predicted label |
|---|---|
| “I feel happy and grateful for everything today.” | Positive |
| “I am worried about what might happen tomorrow.” | Neutral |
| “I feel sad and lonely today.” | Sadness |
| “This situation makes me extremely angry.” | Anger |

These examples demonstrate model inference; they are not clinical interpretations.

### Step 13 – Save the selected pipeline

The complete selected pipeline (TF-IDF vectorizer plus classifier) is saved using joblib:

```python
model_filename = "best_social_media_emotion_classifier.joblib"
joblib.dump(best_model, model_filename)
```

Because the vectorizer is saved with the classifier, new input text can be passed directly to the loaded pipeline without separately rebuilding the TF-IDF vocabulary.

In Google Colab, the notebook then calls `files.download(model_filename)` to download the artifact.

## 6. Results

The following metrics are the values recorded in the uploaded notebook execution. They are rounded to four decimal places.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Linear SVM** | **0.9637** | **0.9659** | **0.9644** | **0.9651** | **0.9636** |
| Logistic Regression | 0.9545 | 0.9570 | 0.9546 | 0.9557 | 0.9544 |

### Class-wise results for Linear SVM

| Emotion | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Anger | 0.9601 | 0.9789 | 0.9694 | 1,424 |
| Anxiety | 0.9800 | 0.9831 | 0.9816 | 948 |
| Depression | 0.9655 | 0.9512 | 0.9583 | 1,353 |
| Neutral | 0.9615 | 0.9316 | 0.9463 | 1,580 |
| Positive | 0.9497 | 0.9770 | 0.9631 | 1,953 |
| Sadness | 0.9788 | 0.9646 | 0.9717 | 1,244 |

### Result interpretation

- Linear SVM achieved **96.37% accuracy** and a **0.9651 macro F1-score** on the notebook's held-out test split.
- Logistic Regression achieved **95.45% accuracy** and a **0.9557 macro F1-score**.
- Linear SVM outperformed Logistic Regression on all five aggregate metrics reported by the notebook.
- The highest Linear SVM class-wise F1-score was for Anxiety (0.9816); the lowest was for Neutral (0.9463).
- Based on the notebook's stated selection rule (highest macro F1), Linear SVM is the selected model.

These are the notebook's recorded results, not a guarantee that a fresh run will reproduce exactly the same values with different data files, package versions, preprocessing, or runtime conditions.

## 7. How to run the project

### Option A – Google Colab (matches the notebook)

1. Download the dataset ZIP from the [Mendeley Data Version 2 page](https://data.mendeley.com/datasets/rw57wvg6z2/2).
2. Open the notebook in Google Colab.
3. Run the cells in order from top to bottom.
4. When the upload prompt appears, select the downloaded dataset ZIP file.
5. Allow the notebook to extract the CSV, inspect and preprocess the data, train both classifiers, and evaluate them.
6. Review the metric comparison, classification reports, and confusion matrices.
7. Run the final cells to generate example predictions and download `best_social_media_emotion_classifier.joblib`.

The notebook imports `google.colab.files`, so its upload and download cells are designed for Google Colab.

### Option B – Run the trained model for prediction

After downloading the model artifact, place it in your working directory and load it with joblib:

```python
import joblib

model = joblib.load("best_social_media_emotion_classifier.joblib")

texts = [
    "I feel happy and grateful today.",
    "This situation makes me extremely angry."
]

predictions = model.predict(texts)

for text, prediction in zip(texts, predictions):
    print(f"Text: {text}")
    print(f"Predicted emotion: {prediction}")
```

Use a compatible Python/scikit-learn environment when loading a joblib artifact. Scikit-learn does not guarantee that serialized estimators are portable across arbitrary library versions.

## 8. Limitations and responsible use

- The task is limited to the six labels supplied by this dataset; it does not cover every possible emotion or social-media topic.
- Text-only features do not include images, video, user context, conversation history, or platform metadata.
- Class labels and writing styles in the dataset may not represent every platform, language, region, or population.
- Sarcasm, slang, spelling variations, code-switching, context-dependent expressions, and ambiguous text may lead to incorrect predictions.
- A high test score on this dataset does not establish performance on new platforms or real-world populations. External validation is needed before deployment.
- `Depression` and `Anxiety` predictions must not be treated as diagnoses or used as a substitute for qualified professional assessment.
- The notebook uses a single stratified 80/20 split; it does not report cross-validation, hyperparameter tuning, calibration, or external test-set evaluation.
- The saved model should be treated as a research/educational artifact, not a production moderation or healthcare system.

## 9. Possible future improvements

These are potential extensions; they are **not implemented** in the uploaded notebook:

- Compare TF-IDF baselines with transformer models such as BERT or RoBERTa.
- Use cross-validation and systematic hyperparameter search.
- Evaluate generalization on a separate dataset or a time/platform-based holdout.
- Inspect errors and confusion patterns, especially for classes with lower recall or F1.
- Add a documented inference interface and input validation.
- Monitor prediction quality and data drift before any real-world deployment.

## 10. References and citation

**Dataset citation**

Hossain, M. R. (2026). *Multiclass Social Media Dataset for Mental Health and Emotion Classification* (Version 2). Mendeley Data. https://doi.org/10.17632/rw57wvg6z2.2

**Dataset record:** https://data.mendeley.com/datasets/rw57wvg6z2/2

Please retain the dataset attribution and verify the current dataset record for its licence and reuse conditions when redistributing the dataset or publishing work based on it.

---

## 11. Conclusion

This project implements a six-class social-media text classifier using TF-IDF features with Linear SVM and Logistic Regression. Both models are trained and evaluated using the same stratified 80/20 split. In the saved notebook run, Linear SVM achieved the best macro F1-score (0.9651) and was saved as `best_social_media_emotion_classifier.joblib`. The notebook provides the complete workflow from dataset upload and preprocessing through evaluation, sample inference, and model export.

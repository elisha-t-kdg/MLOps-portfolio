# Flower Classifier – MLOps Portfolio

A web app that recognises five types of flowers: **daisy, dandelion, roses, sunflowers and tulips**. Upload a photo and the app predicts which flower it is.

**[Try the live app](https://flower-web-mfbwjpseaa-ew.a.run.app)** (the first visit can take about a minute, because the app switches off when nobody is using it)

- Trained model: [Hugging Face](https://huggingface.co/elisha-t-kdg/flower-classifier-mobilenetv2)
- Container image: [Docker Hub](https://hub.docker.com/r/elishakdg/flower-web)

## Tools used

| Tool | Used for |
|------|----------|
| TensorFlow / Keras | Training the model (transfer learning with MobileNetV2) |
| Hydra | Paths, data and model settings in YAML files |
| MLflow | Tracking experiments, plots and models |
| DVC | Versioning the dataset |
| Hugging Face Hub | Storing the final model |
| FastAPI | Upload page and predictions |
| pytest and Ruff | Unit tests and code style |
| Docker and GitHub Actions | Building, testing and publishing the app |
| Google Cloud Run | Hosting the live app |

## Project structure

```
├── .github/workflows/tests.yml   # Lint, tests, container build and push
├── conf/                         # Hydra configuration
│   ├── config.yaml
│   ├── data/flowers.yaml
│   └── model/mobilenetv2.yaml
├── data/                         # Datasets, tracked with DVC
├── src/flower_classifier/
│   ├── flower_data.py            # Split and augment the photos
│   ├── flower_model.py           # Build and train the model
│   ├── final_evaluation.py       # Evaluate the chosen model on the test set
│   ├── download_model.py         # Get the final model from MLflow
│   ├── upload_model.py           # Upload the final model to Hugging Face
│   └── flower_web.py             # FastAPI web app
├── tests/                        # Unit tests
├── Dockerfile
└── pyproject.toml                # Dependencies and tool settings
```

## Installation

Requires Python 3.13. The commands are for Windows PowerShell.

```powershell
git clone https://github.com/elisha-t-kdg/MLOps-portfolio.git
cd MLOps-portfolio
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Create a `.env` file in the main folder. The web app only needs this line:

```
HF_REPO_ID=elisha-t-kdg/flower-classifier-mobilenetv2
```

`download_model.py` also needs `MLFLOW_TRACKING_URI` and `MLFLOW_RUN_ID`.

## Run the web app

With Docker:

```powershell
docker run --rm -p 8000:8000 elishakdg/flower-web
```

Or without Docker:

```powershell
python -m uvicorn flower_classifier.flower_web:app --app-dir src
```

Then open http://127.0.0.1:8000. The API documentation is at http://127.0.0.1:8000/docs.

## Data

The dataset has 3,670 flower photos. They are split into 70% training, 15% validation and 15% test **before** augmentation, so copies of the same photo never end up in different sets.

Only the training photos are augmented: each one gets 5 extra versions with random flips, rotation, zoom, cropping, brightness and contrast. Colours are not shifted, because colour helps to tell the flowers apart.

Both the original and the processed data are tracked with DVC. The DVC storage is a local folder, so `dvc pull` only works on the machine that has it.

## Train the model

Start MLflow in a separate terminal:

```powershell
mlflow server --host 127.0.0.1 --port 8080
```

Then run the steps:

```powershell
# Split and augment the photos
python src/flower_classifier/flower_data.py

# Train with the settings from conf/
python src/flower_classifier/flower_model.py

# Try several settings (grid search)
python src/flower_classifier/flower_model.py --multirun model.dropout=0.3,0.5 model.dense_units=256,512

# Evaluate the chosen model on the test set
python src/flower_classifier/final_evaluation.py
```

The results are at http://127.0.0.1:8080.

## Model evaluation

### Evaluation approach

Different learning rates, dropout values, layer sizes and random seeds were compared. The final configuration was selected based on its performance on the validation dataset.

| Setting | Values tried | Chosen |
|---------|--------------|--------|
| Learning rate | 0.001, 0.0001 | 0.0001 |
| Dropout | none, 0.3, 0.5 | 0.5 |
| Dense units | 256, 512 | 256 |

The first experiments also logged the test accuracy. Training and final evaluation were then split into separate scripts, so the test set is only used to evaluate the selected model.

The test dataset contains 556 images across the five flower categories. The model was evaluated using accuracy, precision, recall, F1-score and a confusion matrix.

### Final test results

| Metric            | Result |
|-------------------|-------:|
| Test accuracy     | 89.03% |
| Macro F1-score    |  0.888 |
| Weighted F1-score |  0.891 |

### Performance per class

| Flower class | Precision | Recall | F1-score |
|--------------|----------:|-------:|---------:|
| Daisy        |     0.895 |  0.885 |    0.890 |
| Dandelion    |     0.955 |  0.934 |    0.944 |
| Roses        |     0.833 |  0.825 |    0.829 |
| Sunflowers   |     0.925 |  0.934 |    0.930 |
| Tulips       |     0.832 |  0.860 |    0.846 |

Dandelions and sunflowers were classified particularly well, while roses and tulips were more challenging. The confusion matrix shows why: 13 roses were predicted as tulips, and 11 tulips as roses.

## Tests and CI/CD

```powershell
ruff check src tests
pytest
```

The tests cover about 87% of the counted code, and at least 75% is required. The scripts that only train, download or upload the final model are not counted.

On every push to `main`, GitHub Actions:

1. checks the code style with Ruff
2. runs the unit tests
3. builds the container and pushes it to Docker Hub, only if steps 1 and 2 pass

The live app is updated manually with `gcloud run deploy`.

# ModelGuard

ModelGuard is a local Flask app with separate workspaces for tabular model checking/training and image model training/testing.

## Run

1. Install the core packages with `python -m pip install -r requirements.txt`.
2. For `.tflite` inference, install a compatible runtime in the same Python environment. For example, `python -m pip install ai-edge-litert` or install TensorFlow if your Python version/platform supports it.
3. On Windows, run `run_offline_app.bat`.
4. On this computer, open <http://127.0.0.1:5000> and choose a workflow. To connect from another device on the same network, open `http://<computer-ip>:5000` using this computer's IPv4 address from `ipconfig`.

The dashboard provides separate routes for **Upload Model**, **Make Prediction**, **Explain Prediction**, **Train a Model**, **My Models**, **Datasets**, **Reports**, and **Documentation**. `/explain` lists saved tabular model checks that can be reopened at `/explain/<run-id>`; explanations are rendered from the saved inference result. Image explanations appear on the image test results page and are not persisted in this report list.

For Windows PowerShell, from the `Modelguard` folder:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install ai-edge-litert
.\run_offline_app.bat
```

If `ai-edge-litert` is not available for the Python version in use, install a supported TensorFlow build and launch the app with that same Python environment.

## Model checking

The checker accepts `.keras` models loaded in safe mode, `.tflite` models with one input and output (requires a Lite runtime), and `.onnx` tabular models with one input and output (requires `onnxruntime`). CSV inputs must match the model's feature names, order, shape, and expected types. Image inputs are handled on the separate Image Model Testing page.

### Upload and validate a tabular model

Open **Upload Model** to load a supported `.onnx`, `.tflite`, or safe-mode `.keras` model and inspect its exposed prediction interface, input/output dimensions, and detected task before preparing evaluation data. The endpoint has a 32 MB request limit and does not retain uploaded models. Safe-mode Keras loading may use a temporary file that is removed after validation. Model loading does not prove compatibility with a particular dataset; confirm feature names, order, types, and outputs in **Make Prediction**, which runs actual inference and reports any available explanation. The model must be uploaded again on that page.

This validation page is for tabular inference. Use **Test an Image Model** for supported image classifiers. Neither workflow deserializes arbitrary pickle/joblib uploads.

## Image model testing

Open **Test an Image Model** and either upload an external `.tflite` model with a JPG/JPEG/PNG image or select a saved ModelGuard-trained `.keras` image model. Saved Keras models use their recorded dimensions, preprocessing, and class order. Integer tensors can use automatic normalization selection when their affine quantization parameters describe a standard pixel range. Float models require a known range from their training pipeline. The app quantizes/dequantizes using tensor scales and zero points, including per-axis metadata. It checks output vectors for probability-like values and does not apply Softmax a second time when they already look probabilistic.

Enter class labels in their exact output order, one per line (or comma-separated). If no labels are provided, outputs are shown as generic class indices. The page separates image-level measurements (RGB histograms and dominant colours, LBP/GLCM texture summaries, grayscale entropy, and gradient/edge summaries), model explanation, and prediction validation. A signed 6 × 6 neutral-gray occlusion map shows spatial score sensitivity for compatible rank-4 inputs. Red means the visible region supported the selected class score; blue means hiding that region raised the score. Controlled experiments compare the target score for grayscale, Gaussian blur, an edge representation, and a central gray mask using the same TFLite preprocessing and output interpretation. These are individual modified-input comparisons, not percentages of feature importance. Transformations can alter multiple visual properties and may create out-of-distribution inputs; their score changes are conditional on the chosen transformations. Image descriptors are not proof of what the model learned. An optional known label is compared with the single prediction; it does not produce an accuracy metric.

For the exact CanSat `terrain_model_int8.tflite` fingerprint, ModelGuard applies the neighboring deployment scripts' preprocessing: RGB, stretch resize to 224 × 224 using OpenCV `INTER_LINEAR`, and raw `uint8` pixels. The model input metadata is `[1,224,224,3]`, `uint8`, scale `1`, zero point `0`; the graph performs its own internal input conversion. Its output is `[1,6]`, `uint8`, scale `1/256`, zero point `0`, and the graph ends with `SOFTMAX` followed by quantization. A conflicting submitted pixel range is explicitly reported and the recognized model profile is applied. The diagnostics panel displays raw pixels, actual tensor values, quantized output, interpretation, and label index mapping. The neighboring scripts list `barren, building, grass, road, vegetation, water`; this order is deployment-code-derived, not verified from an embedded training label map. The training configuration was not found, so that mapping remains a stated limitation.

External uploads on this page remain limited to single-image TensorFlow Lite classifiers with one rank-3 or rank-4 image input and one multi-class score vector. Saved ModelGuard-generated Keras image models are also supported for single-image predictions using their recorded preprocessing and class mapping. Grad-CAM and Integrated Gradients are not implemented. Arbitrary external Keras, ONNX, PyTorch, and scikit-learn image models are not loaded here. Object detection, segmentation, dynamic image dimensions, and multi-input/multi-output models are unsupported. Do not assume output label order or training preprocessing unless verified from training/export materials.

### CanSat terrain sample diagnosis

The model and `dataset/grass/meadow_016.jpg` are in the adjacent CanSat project directory, not bundled inside this workspace. The real-model regression test expects `grass` from that dataset folder. Run it by setting `MODELGUARD_CAN_SAT_MODEL` and `MODELGUARD_MEADOW_IMAGE` to those files before invoking unittest. This is a single-image regression check, not a model accuracy evaluation.

Run the image inference tests from the project folder with `py -3.13 -m unittest discover -s tests -v`. Most tests use a mock TFLite interpreter; the optional environment-configured regression uses the real model and labelled meadow image.

Pickle/joblib (`.pkl`, `.pickle`, `.joblib`, `.sav`), legacy Keras H5 (`.h5`), and TorchScript uploads are blocked because deserialization can execute code. ModelGuard does not deserialize arbitrary uploaded model files. A pipeline generated by ModelGuard training is available for checking through the saved training run selector; the app only loads its own generated artifact from its internal directory. Convert other trusted sklearn models to ONNX or a supported safe format first.

When available, SHAP permutation values are calculated for supported tabular models. Otherwise, the checker reports exposed native feature importance or a labeled one-feature-at-a-time sensitivity estimate. Missing attributions are not fabricated. These explanations describe model behavior and do not establish causation.

## Model training

Upload a CSV and inspect sample rows, columns, data types, missing values, and duplicates before training. Choose classification, regression, or clustering. Supervised workflows exclude the selected target from model inputs. Classification and regression use random holdouts, stratifying classification when possible, or an optional chronological holdout by a parseable date column. Preprocessing is fitted on training rows only: numeric values are median-imputed and scaled; categorical values are mode-imputed and one-hot encoded.

Available estimators include linear/ridge/lasso regression, logistic regression, decision trees, random forests, gradient boosting, SVM, KNN, KMeans, DBSCAN, and configurable scikit-learn neural networks. Neural network settings cover hidden layer sizes, activation, learning rate, batch size, epochs, and L2 regularization. Keras-based tabular training and optional XGBoost/LightGBM are not included in this build.

Tabular uploads accept CSV, XLSX (openpyxl), Parquet (optional pyarrow), and ZIP containing exactly one supported table file. The app inspects an upload in memory; ZIP members are validated and are never extracted. Uploads are capped at 32 MB; ZIPs are capped by member count, member size, total expanded size, and compression ratio. Training accepts these formats, uses at most 100,000 read rows, and caps model runs at 50,000 rows and 100 columns.

Each completed supervised or clustering run saves a fitted pipeline, JSON report, and holdout predictions under `models/training_runs/` and `reports/training_runs/`. Recent runs are listed in the training workspace. The report includes real holdout metrics for supervised tasks; clustering reports cluster sizes, noise rows, and internal separation scores when defined. Additional unsupervised tools are available under **Train a Model ? Unsupervised**: K-Means, DBSCAN, Agglomerative clustering, Gaussian mixtures; PCA and t-SNE projections; and Isolation Forest, Local Outlier Factor, and One-Class SVM anomaly flags. UMAP is available after installing the optional requirements. Unsupervised inputs are limited to 10,000 rows and 50 source columns.

### Image classification training

Open **Train image classifier** from the home page. Upload a ZIP of class folders (`Class/image.jpg`) or pre-split folders (`train/Class`, `validation/Class`, optional `test/Class`). ZIP paths and symlinks are checked, JPG/JPEG/PNG payloads are decoded before training, and archive expansion is bounded. Class-only datasets are split per class using the configurable validation/test percentages; provided validation and test folders remain held out from training. Each class needs enough images for every configured split.

Training runs in a separate Python worker with TensorFlow/Keras. It supports a custom CNN trained from scratch and MobileNetV2 trained from scratch or transfer learning. Transfer mode uses ImageNet weights only when requested, or a compatible local `.weights.h5` checkpoint; if the requested pretrained weights cannot load, the job fails instead of falling back to random initialization. Epoch progress comes from Keras callbacks. The UI displays real train/validation logs, evaluation metrics, a confusion matrix, per-class classification report, and training duration. Test accuracy and test evaluation are shown only when a separate test split exists; otherwise evaluation is labeled validation. GPU presence is reported, but GPU use is explicitly left unverified.

Completed models and metadata are stored in `models/image_training/<run-id>/`; datasets and job logs/configuration are kept separately under `datasets/image_training/` and `reports/image_training/`. Download the actual worker Python source and the selected JSON configuration from the results. Saved `.keras` models appear in **Test Image** and use their stored RGB dimensions and class mapping. TFLite export is not included in this workflow.

Install TensorFlow in a 64-bit Python 3.10–3.13 environment. For example, from the `Modelguard` folder on Windows:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install -r requirements-image-training.txt
py -3.13 -m flask --app src.app run --host 0.0.0.0 --port 5000
```

Binding to `0.0.0.0` makes the app available to devices that can reach this computer on the local network. It does not publish the app to the public internet. Windows Firewall may ask to allow Python on a private network.

Native Windows TensorFlow runs on CPU; for CUDA GPU training use a supported WSL2/Linux setup. ModelGuard reports GPU detection from TensorFlow but does not claim that the device was used for every operation.

## Model registry

Open **Model Registry** from the home page to browse artifacts generated by ModelGuard training. Each entry shows the recorded task and learning paradigm, feature names, preprocessing pipeline, available evaluation paths, recorded holdout metrics, and known limitations. You can open a saved artifact in the existing model checker or download its model and run metadata. Classification label names are not stored in the current training report, so the registry marks them as unknown rather than inferring them.

This first registry version indexes ModelGuard-generated tabular training runs only. It does not register arbitrary uploaded files or load pickle/joblib files to inspect them. Reinforcement learning agents have their own saved-agent list and JSON evaluation reports.

## Limits and local security

The image testing route limits a request to 24 MB, the model to 20 MB, the image to 8 MB, and images to 20 megapixels. CSV/XLSX/Parquet readers process at most the first 100,000 rows. DBSCAN is capped at 20,000 rows. Tree count, network size, training iterations, dataset dimensions, and upload expansion are bounded. RL currently allowlists only Gymnasium FrozenLake-v1, with 4?4 or 8?8 maps, up to 5,000 training episodes, 200 evaluation episodes, at most 200 steps per episode, and a 45-second worker timeout. The Gym environment runs in a separate process and only the Q table and JSON summary are saved.

Install the core dependencies and optional adapters on Windows with:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install -r requirements-optional.txt  # optional: Parquet and UMAP
py -3.13 -m unittest discover -s tests -v
.\run_offline_app.bat
```

Supported checker runtimes run in the local app process; this version has no OS-level sandbox or multi-user isolation. Use only model files from sources you trust.

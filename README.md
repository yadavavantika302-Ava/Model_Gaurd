# ModelGuard

ModelGuard is a local Flask application for inspecting, testing, training, and tracking machine learning models. It includes separate workflows for tabular data and image classifiers.

## Features

- Check supported tabular models and run predictions with CSV data.
- Train classification, regression, and clustering models from tabular datasets.
- Train and test image classifiers, including TensorFlow Lite models.
- Review reports, saved training runs, and the model registry.
- Run locally; uploads and generated artifacts are handled by the local application.

## Quick start

The application lives in the [`Modelguard/`](Modelguard/) directory. On Windows, open PowerShell there and run:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install -r requirements-optional.txt
.\run_offline_app.bat
```

Then open <http://127.0.0.1:5000> on this computer. To connect from another device on the same network, use `http://<computer-ip>:5000`; find the computer's IPv4 address with `ipconfig`. Image model training with TensorFlow requires the additional `requirements-image-training.txt` dependencies; see the detailed guide for setup.

## Documentation

See [`Modelguard/README.md`](Modelguard/README.md) for supported model formats, training workflows, optional dependencies, limits, and detailed setup instructions.

## Security

ModelGuard blocks arbitrary pickle/joblib model uploads because deserializing them can execute code. Use only model files from sources you trust. This is a local development application, not a hardened multi-user service.

# Lung segmentation app: course template

Template repository for the hands-on session of **Advanced topics in Machine Learning and Neural Networks:
Models, Operations, and Management**, a course of the **Master's Degree in Health Informatics**, the joint
degree of Università Vita-Salute San Raffaele and Politecnico di Milano. Academic year 2026/2027.

During the session the students train a U-Net that segments the lungs in CT slices (on Kaggle). With this
repository they take the trained model out of the notebook: they load it on their laptop and use it on new
images, wrap it in a Streamlit web app, publish the app on Streamlit Community Cloud, and pack it in a Docker image.

## For students of the course

This is the repository of day 5. Click **Use this template -> Create a new repository** to make your own copy,
then follow [GUIDE.md](GUIDE.md), phase by phase.

| Phase | |
|---|---|
| 1 | Your copy of the project |
| 2 | The environment, with uv |
| 3 | Your model on new images: complete `model.py` |
| 4 | The web app on your laptop |
| 5 | Your work on GitHub |
| 6 | The app on the internet (Streamlit Community Cloud) |
| 7 | The app in a container (Docker) |

You need uv, Git, Visual Studio Code, a GitHub account, an account on Streamlit Community Cloud and the model
`lung_segmenter.pth` that you trained on Kaggle.

## Contents

| | |
|---|---|
| `GUIDE.md` | The guide of the session, in seven phases. |
| `model.py` | The network, the preprocessing and the prediction: three steps for the students to complete. |
| `app.py` | The Streamlit app. It uses the functions of `model.py`. |
| `solution/model.py` | `model.py` completed. |
| `pretrained/` | A model trained by the teaching staff, for students without their own. |
| `samples/` | Three CT slices with their reference lung masks. |
| `pyproject.toml`, `uv.lock`, `.python-version` | The environment: Python 3.12, PyTorch 2.9.1, MONAI 1.6.2 and Streamlit at pinned versions. |
| `Dockerfile` | The image of the app, built from the same `uv.lock`. |

## Running it

With the three steps of `model.py` completed (or `solution/model.py` copied onto it) and a model saved as
`lung_segmenter.pth` next to `app.py`:

```
uv sync                           # the environment, from uv.lock
uv run python model.py            # each step, and the Dice on samples/case_0010.nii.gz
uv run streamlit run app.py       # the app, at http://localhost:8501
```

With the course model, `case_0010.nii.gz` gives a lung area of 361.0 cm² and a Dice of 0.996.

The same environment is built by Streamlit Community Cloud, which reads `uv.lock` (main file `app.py`), and by the
Docker image:

```
docker build -t lung-app .
docker run -p 8501:8501 lung-app
```

The PyTorch build has no CUDA on Linux and Windows. The environment runs on Windows (x64), Linux and macOS on
Apple silicon (macOS 14 or later). PyTorch 2.9 does not support Macs with an Intel processor.

## Data and model

The images in `samples/` come from LUNA16 (https://luna16.grand-challenge.org/), licence CC BY 4.0, a subset of
LIDC-IDRI (CC BY 3.0). Reference: A. A. A. Setio et al., *Validation, comparison, and combination of algorithms for
automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge*, Medical Image
Analysis 42, 2017. The reference masks are the automatic lung masks distributed with LUNA16.

The model in `pretrained/` is a 2D U-Net (MONAI) trained on axial slices of LUNA16 with the notebook of the
course: 256 x 256 input, Hounsfield window -1000 to 400 HU, two output classes (background, lung).

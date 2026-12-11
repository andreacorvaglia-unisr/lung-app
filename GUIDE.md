# Guide - Your model in a web app

Day 5 of the hands-on session. Your model leaves Kaggle: you use it on your laptop on images it has never seen,
you put it in a web app, you publish the app on the internet, and you see the same app packed in a container.

The work is divided in seven phases. Do them in order. Each phase ends with **Done when**: go to the next phase
only when what it describes is on your screen.

| Phase | What you do | Done when | Time |
|---|---|---|---|
| 1 | Your copy of the project | VS Code shows the folder `lung-app` with `lung_segmenter.pth` in it | 15 min |
| 2 | The environment | `uv run python model.py` prints `STEP 1 not done yet` | 10 min |
| 3 | Your model on new images | `uv run python model.py` prints `STEP 3 ok` and a Dice above 0.9 | 40 min |
| 4 | The web app on your laptop | the browser shows the three images, the lung area and your name | 15 min |
| 5 | Your work on GitHub | your repository on github.com shows `lung_segmenter.pth` and your `model.py` | 10 min |
| 6 | The app on the internet | the app opens at your `.streamlit.app` address | 20 min |
| 7 | The app in a container (Docker) | the teacher's container serves the app at `http://localhost:8501` | 15 min |

**What you need before phase 1**

- uv, Git and Visual Studio Code installed on your laptop, as in the setup guide;
- a GitHub account, with VS Code signed in to it;
- an account on Streamlit Community Cloud: https://share.streamlit.io, **Continue with GitHub**;
- your model `lung_segmenter.pth`, downloaded from Kaggle at the end of STEP 11 of the project.
  If you do not have it, you use the course model in the folder `pretrained` (phase 1, point 5).

---

## Phase 1 - Your copy of the project

The course project is a **template** on GitHub. You make your own copy of it, then you download your copy on your
laptop.

1. Open https://github.com/AI-UniSR/lung-app-template and click **Use this template -> Create a new repository**.
2. Owner: your username. Repository name: `lung-app`. Visibility: **Public**. Click **Create repository**.
   Your copy is now at `https://github.com/<your username>/lung-app`.
3. In VS Code open the terminal (**Terminal -> New Terminal**) and download your copy, with your username:

   ```
   git clone https://github.com/<your username>/lung-app.git
   ```

4. Open the folder: **File -> Open Folder**, choose `lung-app`.
5. Put the model in the folder `lung-app`, next to `app.py`:
   - your model: drag `lung_segmenter.pth` from your Downloads folder onto the left panel of VS Code;
   - if you do not have your model: copy `pretrained/lung_segmenter.pth` into `lung-app`.

**Done when:** the left panel of VS Code shows the folder `lung-app`, and in it `app.py`, `model.py` and
`lung_segmenter.pth`.

## Phase 2 - The environment

The packages of the project (PyTorch, MONAI, Streamlit) go in a **virtual environment**: a folder called `.venv`,
private to this project. `pyproject.toml` lists the packages, `uv.lock` fixes their exact versions. The same
`uv.lock` builds the environment on your laptop (now), on Streamlit Community Cloud (phase 6) and in the Docker
image (phase 7): three computers, the same versions.

1. Open a new terminal in VS Code (**Terminal -> New Terminal**). It opens in the folder `lung-app`.
2. Create the environment:

   ```
   uv sync
   ```

   The first time it downloads about 200 MB.
3. Run the check of `model.py`:

   ```
   uv run python model.py
   ```

Every command of this guide starts with `uv run`: it runs the command inside `.venv`. There is nothing to activate.

**Done when:** the last line in the terminal is `STEP 1 not done yet: load_model does not build the network`.
This line means that the environment works and that the model is in its place. Phase 3 is writing STEP 1.

## Phase 3 - Your model on new images

The file `lung_segmenter.pth` contains only the weights. To use them outside the notebook you need three things,
which are the three steps of `model.py`:

| Step | What you write | From the notebook |
|---|---|---|
| 1 | the same network, with your weights loaded into it | STEP 6 of the project |
| 2 | the same preprocessing as in the training | STEP 13 (and STEP 4) |
| 3 | the prediction: from the path of a file to the mask | STEP 13 |

Open `model.py`. Each step has numbered instructions in the comments. After each step:

1. save the file (`Ctrl + S`, on macOS `Cmd + S`);
2. run `uv run python model.py`;
3. read the new line: `STEP 1 ok`, then `STEP 2 ok`, then `STEP 3 ok`.

With the three steps done, the output on `samples/case_0010.nii.gz` is:

```
STEP 1 ok: model loaded
STEP 2 ok: image of shape (1, 256, 256), values from 0.00 to 1.00
STEP 3 ok: mask of shape (256, 256), lung area 361.0 cm²
Dice with the reference mask: 0.996
```

The last line compares your prediction with the reference mask of the image. With your own model the area and
the Dice differ in the decimals.

Run the check on the other two images as well:

```
uv run python model.py samples/case_0002.nii.gz
uv run python model.py samples/case_0020.nii.gz
```

**The error without an error message.** In STEP 2 put a `#` in front of the line `ScaleIntensityRange(...)` and
run `uv run python model.py`. The output still says `STEP 3 ok`, with a lung area that looks normal, and the Dice
falls to 0.5. A model that receives images prepared differently from the training gives wrong masks and no error.
Remove the `#` and run the check again.

**Done when:** for each of the three images `uv run python model.py` prints `STEP 3 ok` and a Dice above 0.9.

**The solution.** The folder `solution` contains `model.py` completed.

- When phase 3 is done, open `solution/model.py` and compare it with yours.
- If phase 3 is not done after 40 minutes, copy the solution onto your file and go on to phase 4:

  ```
  cp solution/model.py model.py
  ```

## Phase 4 - The web app on your laptop

1. Start the app:

   ```
   uv run streamlit run app.py
   ```

   The browser opens `http://localhost:8501`.
2. Click **Browse files** and choose `samples/case_0010.nii.gz`.
3. Open `app.py` and read it. The model and the prediction come from your `model.py`: `app.py` only shows them.
   Streamlit works in this way:
   - the app is a normal Python file, run from the first line to the last; the `st.` commands draw the page;
   - every time the user does something, such as uploading a file, Streamlit runs **the whole file again**;
   - for this reason `@st.cache_resource` keeps the model in memory: without it, the model would be loaded at
     every click;
   - `st.stop()` ends the run: with no file uploaded, nothing below it is shown.
4. Make the app yours: in `app.py` change the text of `st.title(...)`, and write your name in `st.caption(...)`.
   Save, then click **Rerun** at the top right of the page.
5. Leave the app running in this terminal. To stop it: click in the terminal and press `Ctrl + C`.

**Done when:** with `case_0010.nii.gz` the page shows the input, the predicted mask and the overlay, the lung
area (361.0 cm² with the course model), and your name under the title.

## Phase 5 - Your work on GitHub

Streamlit Community Cloud reads the app from your repository on GitHub. Send your work there.

1. In the left bar of VS Code click **Source Control** (the icon with three dots joined by lines).
2. The list shows the changed files: `app.py`, `model.py`, `lung_segmenter.pth`. Write `My model and my app` in
   the message box and click **Commit**. If VS Code asks whether to stage all the changes, click **Yes**.
3. Click **Sync Changes**.

**Done when:** `https://github.com/<your username>/lung-app` shows `lung_segmenter.pth` in the list of files, and
your `model.py` with the three steps written. The folder `.venv` is not there: `.gitignore` keeps it out, because
`uv sync` rebuilds it from `uv.lock`.

## Phase 6 - The app on the internet

1. Go to https://share.streamlit.io and click **Create app**, then **Deploy a public app from GitHub**.
2. Fill in the form:
   - Repository: `<your username>/lung-app`
   - Branch: `main`
   - Main file path: `app.py`
3. Click **Deploy**. Python stays at 3.12, the default, which is the version of the project.
4. Wait while the service installs the packages from `uv.lock` (3 to 5 minutes). The log is in the panel on the
   right.
5. Upload `samples/case_0010.nii.gz` in the published app. Send the address to a classmate.

From now on every **Sync Changes** of phase 5 updates the published app.
Only the files in `samples` go into a public app: never patient data.

**Done when:** the app opens at an address that ends with `.streamlit.app`, and `case_0010.nii.gz` gives the same
lung area as in phase 4.

## Phase 7 - The app in a container (Docker)

Streamlit Community Cloud runs your app because it is a service made for Streamlit apps. A hospital or a company
runs software on its own servers, and receives it as a **container image**: one package with the operating system,
Python, the packages, the code and the model. Any computer with Docker runs the image in the same way, and
nothing else has to be installed on it.

The recipe of the image is the `Dockerfile` of your project. Read it: each instruction has a comment. It starts
from a Linux with Python 3.12 and uv, installs the packages from the same `uv.lock`, copies `app.py`, `model.py`
and `lung_segmenter.pth`, and starts Streamlit.

The teacher runs this phase on the projector. If Docker Desktop is installed on your laptop, run it yourself:

1. Start Docker Desktop and wait until it shows **Engine running**.
2. Stop the app of phase 4 (`Ctrl + C` in its terminal): the container uses the same port, 8501.
3. Build the image (the final dot is part of the command; the first time it takes about 3 minutes):

   ```
   docker build -t lung-app .
   ```

4. Start a container from the image:

   ```
   docker run -p 8501:8501 lung-app
   ```

5. Open `http://localhost:8501` and upload `samples/case_0010.nii.gz`. Stop the container with `Ctrl + C`.

**Done when:** `http://localhost:8501` shows the app while `docker run` is running, and `case_0010.nii.gz` gives the
same lung area as in phases 4 and 6: one model, three environments built from the same `uv.lock`.

---

## Extra exercises (after phase 6)

1. **Dice in the app.** Add a second upload button for the reference mask (`st.file_uploader(..., key="mask")`)
   and show the Dice between `pred` and the mask with `st.metric`. The end of `model.py` computes it.
2. **Transparency.** Add a slider (`st.slider`) for the strength of the red in the overlay.
3. **Download.** Add a button (`st.download_button`) that downloads the predicted mask.

## If something goes wrong

| Problem | Solution |
|---|---|
| `uv` or `git` is not recognised | Close VS Code and open it again. If the error stays, install the program again (setup guide). |
| `streamlit` is not recognised | Write `uv run` in front of the command. |
| `No pyproject.toml found` or `Failed to spawn` | The terminal is not in the folder `lung-app`: open the folder in VS Code (phase 1, point 4), then a new terminal. |
| `lung_segmenter.pth not found` | Put the model in the folder `lung-app`, next to `app.py`, with exactly this name (phase 1, point 5). |
| `Error(s) in loading state_dict` or `size mismatch` | STEP 1: the three numbers of the network are not the ones of the notebook. |
| The Dice printed by `model.py` is below 0.9 | STEP 2: the preprocessing is not the one of the training. Compare it with STEP 13 of the notebook. |
| **Sync Changes** asks for a password or fails | Sign in to GitHub in VS Code: the accounts icon at the bottom of the left bar. |
| The deploy stops while installing the packages | Read the last lines of the log on the right and call a teacher. |
| The published app shows a sleeping page | Streamlit Community Cloud puts apps to sleep after 12 hours without visits: click the button to wake it up. |
| `docker` is not recognised, or `docker build` cannot connect | Docker Desktop is not running: start it and wait for **Engine running**. |
| `docker run` says that port 8501 is already allocated | The app of phase 4 is still running: stop it with `Ctrl + C` in its terminal. |

## To go further

- uv: https://docs.astral.sh/uv/
- Streamlit: https://docs.streamlit.io/
- Streamlit Community Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
- GitHub, first steps: https://docs.github.com/en/get-started/start-your-journey/hello-world
- Git cheat sheet: https://education.github.com/git-cheat-sheet-education.pdf
- Docker, getting started: https://docs.docker.com/get-started/

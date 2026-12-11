"""SOLUTION: model.py with the three steps completed.

Use it as GUIDE.md says (phase 3): copy this file onto the model.py of the main folder, next to app.py.
It does not run from this folder.

Your model outside the notebook.

In the notebook you trained a network and saved its weights in lung_segmenter.pth.
Here you use them on new images, on your laptop, without a GPU.

Complete the three steps, from top to bottom. After each step, check your work in the terminal:

    uv run python model.py

The web app (app.py) imports the functions of this file: when they work, the app works.
"""
import sys
from pathlib import Path

import nibabel as nib
import torch
from monai.networks.nets import UNet
from monai.transforms import Compose, EnsureChannelFirst, LoadImage, Resize, ScaleIntensityRange

IMG_SIZE = 256
MODEL_PATH = Path(__file__).parent / "lung_segmenter.pth"


# ----------------------------------------------------------
# STEP 1: The network and its weights
# ----------------------------------------------------------
# The file .pth contains only numbers: the weights learned in the training. It does not contain the network.
# To use it, you build the same network as in the notebook, empty, and then you load the numbers into it.
#
# 1. Remove the # in front of the lines of model = UNet(...) (select them and press Ctrl+/, on macOS Cmd+/).
# 2. Fill the three ... with the same values as in the notebook (STEP 6 of the project).
# 3. Load the weights into the network:   model.load_state_dict(torch.load(path, map_location="cpu"))
#    map_location="cpu": the weights were saved on the GPU of Kaggle, your laptop has none.
# 4. Put the network in evaluation mode:   model.eval()
#
# Check: uv run python model.py   prints "STEP 1 ok".
# If you see "Error(s) in loading state_dict": the network is not the same as in the notebook.

def load_model(path=MODEL_PATH):
    """Build the network and load the trained weights. Returns the model, ready to predict."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{Path(path).name} not found. Copy your model next to app.py. "
            "If you do not have it, copy the one in the folder 'pretrained'."
        )

    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    return model


# ----------------------------------------------------------
# STEP 2: The preprocessing
# ----------------------------------------------------------
# The model has learned from images prepared in one precise way. A new image must be prepared in exactly
# the same way, otherwise the model makes mistakes, without any error message.
#
# 1. Copy inference_transforms from the notebook (STEP 13 of the project). It has the same steps as
#    val_transforms (STEP 4), for the image only: load, add the channel, rescale the intensities, resize.
#    There is no label here, so the transforms have no final d: LoadImage(image_only=True),
#    EnsureChannelFirst(), ScaleIntensityRange(...), Resize(...).
#
# Check: uv run python model.py   prints "STEP 2 ok".

inference_transforms = Compose([
    LoadImage(image_only=True),
    EnsureChannelFirst(),
    ScaleIntensityRange(a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    Resize(spatial_size=(IMG_SIZE, IMG_SIZE), mode="bilinear"),
])


# ----------------------------------------------------------
# STEP 3: From a file to a mask
# ----------------------------------------------------------
# The same function segment of the notebook (STEP 13), with two differences:
#   - the model is an argument of the function;
#   - there is no GPU: no .to(device) and no .cpu().
#
# 1. Apply inference_transforms to image_path: you get the image, shape (1, 256, 256).
# 2. Add the batch dimension with [None]: shape (1, 1, 256, 256).
# 3. Compute the outputs of the model, inside   with torch.no_grad():
# 4. pred is the predicted class of each pixel: outputs.argmax(dim=1)[0]
# 5. Return the image without the channel and the mask, as numpy arrays:
#        return image[0].numpy(), pred.numpy()
#
# Check: uv run python model.py   prints "STEP 3 ok", a lung area of about 360 cm² and a Dice above 0.9.

def segment(model, image_path):
    """Predict the lung mask of a CT slice. Returns (image, pred), two arrays of shape (256, 256)."""
    image = inference_transforms(image_path)      # (1, 256, 256)
    batch = image[None]                           # (1, 1, 256, 256)
    with torch.no_grad():
        outputs = model(batch)
    pred = outputs.argmax(dim=1)[0]               # (256, 256)
    return image[0].numpy(), pred.numpy()


# ----------------------------------------------------------
# Already written: you do not need to change it
# ----------------------------------------------------------

def lung_area_cm2(pred, image_path):
    """Area of the lungs in the mask, in cm². pred has 1 for each lung pixel."""
    nii = nib.load(image_path)
    spacing_x, spacing_y = nii.header.get_zooms()[:2]    # mm per pixel in the original image
    size_x, size_y = nii.shape[:2]
    pixel_area = (spacing_x * size_x / IMG_SIZE) * (spacing_y * size_y / IMG_SIZE) / 100
    return float(pred.sum() * pixel_area)


if __name__ == "__main__":
    # uv run python model.py                    uses samples/case_0010.nii.gz
    # uv run python model.py path/to/file.nii   uses another file
    image_path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "samples" / "case_0010.nii.gz"

    try:
        model = load_model()
    except NameError:
        sys.exit("STEP 1 not done yet: load_model does not build the network")
    print("STEP 1 ok: model loaded")

    if inference_transforms is None:
        sys.exit("STEP 2 not done yet: inference_transforms is None")
    image = inference_transforms(image_path)
    print(f"STEP 2 ok: image of shape {tuple(image.shape)}, values from {image.min():.2f} to {image.max():.2f}")

    result = segment(model, image_path)
    if result is None:
        sys.exit("STEP 3 not done yet: segment returns nothing")
    image, pred = result
    print(f"STEP 3 ok: mask of shape {pred.shape}, lung area {lung_area_cm2(pred, image_path):.1f} cm²")

    # The files of 'samples' have a reference mask: compare the prediction with it
    mask_path = Path(str(image_path).replace(".nii.gz", "_mask.nii.gz"))
    if mask_path.exists() and mask_path != Path(image_path):
        mask = Compose([LoadImage(image_only=True), EnsureChannelFirst(),
                        Resize(spatial_size=(IMG_SIZE, IMG_SIZE), mode="nearest")])(mask_path)[0].numpy()
        true = (mask == 1) | (mask == 2)                       # labels 1 and 2 are the two lungs
        dice = 2 * (pred * true).sum() / (pred.sum() + true.sum())
        print(f"Dice with the reference mask: {dice:.3f}")
        if dice < 0.9:
            print("The prediction is far from the reference mask. Is STEP 2 the same as in the notebook?")

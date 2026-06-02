import os
import gdown

MODEL_PATH = "resnet50_retina_classifier.h5"

if not os.path.exists(MODEL_PATH):

    url = "https://drive.google.com/uc?id=1TjEPr1q-zd1mqwG36tDv_XnOCTHOmvyP"

    gdown.download(url, MODEL_PATH, quiet=False)

print("Model Ready")
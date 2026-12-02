#!/bin/bash
# Alternative to setup_env.sh: use HiPerGator's prebuilt GPU TensorFlow module and add the
# few extra packages in a small venv on top of it (no CUDA setup needed).
# Usage (any HiPerGator terminal):  bash hpc/setup_module_env.sh [group]
set -euo pipefail
GROUP=${1:-eel5840}
TF_MODULE=${TF_MODULE:-tensorflow/2.19}
BASE=/blue/$GROUP/$USER
mkdir -p "$BASE/envs" 2>/dev/null || BASE=$HOME
VENV=$BASE/envs/tf-module
module purge
module load "$TF_MODULE"
python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
# Pin numpy to the module's version so pip can't replace it and break TensorFlow.
NUMPY=$(python -c "import numpy; print(numpy.__version__)")
pip install -q "numpy==$NUMPY" albumentations==2.0.8 opencv-python-headless scikit-image \
    scikit-learn joblib pandas matplotlib tqdm
echo "$TF_MODULE" > "$VENV/TF_MODULE"
python -c "import tensorflow as tf, keras, albumentations, skimage, sklearn; print('OK  tf', tf.__version__, 'keras', keras.__version__)"
echo "Module env ready at $VENV (jobs will use it automatically)"

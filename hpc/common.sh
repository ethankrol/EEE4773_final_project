# Sourced by the sbatch scripts. GROUP defaults to eel5840 when that folder exists, else your
# primary group (so plain `sbatch hpc/...` finds the same environment as the submit scripts).
if [ -z "${GROUP:-}" ]; then
  if [ -d "/blue/eel5840/$USER" ]; then GROUP=eel5840; else GROUP=$(id -gn); fi
fi
MODULE_VENV=/blue/$GROUP/$USER/envs/tf-module
[ -d "$MODULE_VENV" ] || MODULE_VENV=$HOME/envs/tf-module
if [ -f "$MODULE_VENV/TF_MODULE" ]; then
  # Preferred: HiPerGator's prebuilt GPU TensorFlow + small venv (hpc/setup_module_env.sh)
  # sbatch copies the submitting shell's environment; drop anything a conda env or manual
  # export left behind (e.g. pip cuDNN on LD_LIBRARY_PATH -> CUDNN_STATUS_EXECUTION_FAILED).
  command -v conda >/dev/null && conda deactivate 2>/dev/null || true
  unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV
  module purge
  module load "$(cat "$MODULE_VENV/TF_MODULE")"
  source "$MODULE_VENV/bin/activate"
else
  # Fallback: conda env from hpc/setup_env.sh
  module load conda
  eval "$(conda shell.bash hook)"   # make `conda activate` work in batch shells
  if [ -z "${ENV_DIR:-}" ]; then
    ENV_DIR=/blue/$GROUP/$USER/envs/campus-scenes
    [ -d "$ENV_DIR" ] || ENV_DIR=$HOME/envs/campus-scenes
  fi
  conda activate "$ENV_DIR"
  # Put pip-installed CUDA/cuDNN libraries (tensorflow[and-cuda]) first on the library path.
  NV_DIR=$(python -c "import nvidia; print(list(nvidia.__path__)[0])" 2>/dev/null || true)
  if [ -n "$NV_DIR" ]; then
    NV_LIBS=$(ls -d "$NV_DIR"/*/lib 2>/dev/null | tr '\n' ':')
    export NV_LIBS
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}"
  fi
fi
cd "$SLURM_SUBMIT_DIR"
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p logs

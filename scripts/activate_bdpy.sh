#!/bin/bash

KERNEL_DIR="$HOME/Library/Jupyter/kernels/bdpy-env"
ENV_PATH="$HOME/venvs/bdpy-env"

if [ -d "$KERNEL_DIR" ]; then
  echo "Removing existing kernel spec at $KERNEL_DIR"
  rm -rf "$KERNEL_DIR"
else
  echo "No existing kernel spec found at $KERNEL_DIR"
fi

if [ -d "$ENV_PATH" ]; then
  echo "Activating environment at $ENV_PATH"
  source "$ENV_PATH/bin/activate"
else
  echo "Error: Environment not found at $ENV_PATH"
  exit 1
fi

echo "Installing Jupyter kernel for bdpy-env"
python -m ipykernel install --user --name=bdpy-env --display-name "Python (bdpy-env)"
echo "Done. Please restart VS Code and select the kernel in the notebook."

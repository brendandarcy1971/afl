#!/bin/bash

# Load environment variables from .env (must be in the same folder)
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
else
  echo "❌ .env file not found!"
  exit 1
fi

# Now launch Claude CLI (assuming 'claude' is in your PATH)
claude

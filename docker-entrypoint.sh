#!/bin/bash

# Fix data.yaml paths for Docker environment
sed -i 's|C:\\_UHK\\Uhk.Fim.RelayML\\dataset|/app/dataset|g' /app/dataset/train/merged_yolo/data.yaml
sed -i 's|\\|/|g' /app/dataset/train/merged_yolo/data.yaml

# Run the main script
exec "$@"

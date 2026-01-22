#!/bin/bash

# S3 Sync Script for OCR Model Backup
# This script syncs the models directory to S3

S3_BUCKET=${S3_BUCKET:-atlys-ocr-models}
MODEL_PATH="/models"
DATE=$(date +%Y%m%d)

echo "Starting model backup to S3 bucket: $S3_BUCKET"

# Sync custom models
echo "Syncing custom models..."
aws s3 sync $MODEL_PATH/custom s3://$S3_BUCKET/models/custom/ --exclude "*" --include "*.pt" --include "*.onnx" --include "*.bin" --include "*.json"

# Sync configuration files
echo "Syncing configuration files..."
aws s3 sync $MODEL_PATH/config s3://$S3_BUCKET/models/config/ --exclude "*" --include "*.json" --include "*.yaml" --include "*.yml"

# Create a manifest
echo "Creating backup manifest..."
find $MODEL_PATH -type f -name "*.pt" -o -name "*.onnx" -o -name "*.bin" -o -name "*.json" | \
    xargs -I {} sha256sum {} > $MODEL_PATH/manifest-$DATE.txt
aws s3 cp $MODEL_PATH/manifest-$DATE.txt s3://$S3_BUCKET/manifests/

echo "Backup completed successfully"
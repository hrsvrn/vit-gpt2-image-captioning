#!/bin/bash

# A script to download and set up the COCO 2017 dataset.

# --- Configuration ---
# The directory where the dataset will be stored.
DATA_DIR="coco_2017"

# --- Main Script ---

# Create the main data directory if it doesn't exist
mkdir -p $DATA_DIR
cd $DATA_DIR

# --- Download Files ---
echo "Downloading annotation files (241 MB)..."
wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip

echo "Downloading training images (18 GB)..."
wget -c http://images.cocodataset.org/zips/train2017.zip

echo "Downloading validation images (1 GB)..."
wget -c http://images.cocodataset.org/zips/val2017.zip

# --- Unzip Files ---
echo "Unzipping files..."
unzip -q annotations_trainval2017.zip
unzip -q train2017.zip
unzip -q val2017.zip

# --- Cleanup ---
echo "Cleaning up archive files..."
rm annotations_trainval2017.zip
rm train2017.zip
rm val2017.zip
echo "Dataset is ready in the '$DATA_DIR' directory."
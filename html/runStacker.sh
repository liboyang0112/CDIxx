#! /usr/bin/env bash
source myenv.sh
source selectGPU.sh

# Extract parameters into named variables FIRST (before shift)
DS_DIR="$1"
BKG="$2"
PATTERN="$3"
NMERGE="$4"
OUTPUT_DIR="$5"
SYMMETRIC="$6"
SHIFTX="$7"
SHIFTY="$8"

# Derive paths - run directly in the dataset directory
DS_DIR="${DS_DIR%/}"

cd "${DS_DIR}"

echo "processimg_run ${BKG} ${PATTERN} ${NMERGE} ${OUTPUT_DIR} ${SYMMETRIC} ${SHIFTX} ${SHIFTY}"
processimg_run "${BKG}" "${PATTERN}" "${NMERGE}" "${OUTPUT_DIR}" "${SYMMETRIC}" "${SHIFTX}" "${SHIFTY}" 2>&1

# Move output images from CWD to the output subdir
mkdir -p "${OUTPUT_DIR}"
mv -f bit.png logimagemerged.jpg autocorrelation.jpg "${OUTPUT_DIR}/" 2>/dev/null

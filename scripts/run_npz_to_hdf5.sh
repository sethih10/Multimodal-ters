#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH -c 16
# SBATCH --partition=batch
# SBATCH -o /scratch/work/sethih1/slurm_logs_planar_again/npz_to_hdf5_%j.out

# ============================================
# NPZ to HDF5 Converter
# Converts NPZ files to HDF5 format with pre-computed channels and targets
# 
# Usage: 
#   sbatch run_npz_to_hdf5.sh                    # Convert all splits
#   sbatch run_npz_to_hdf5.sh train              # Convert only train
#   sbatch run_npz_to_hdf5.sh val                # Convert only val
# ============================================

# --- EDIT THESE PATHS ---
BASE_NPZ_DIR="/scratch/phys/sin/sethih1/Extended_TERS_data/planar_oct_2025/planar_again/planar_npz_0.05"
OUTPUT_DIR="/scratch/phys/sin/sethih1/Multimodal_TERS/planar_hdf5_0.05"
# ------------------------

# Conversion settings
CIRCLE_RADIUS=5
COMPRESSION="gzip"
COMPRESSION_LEVEL=4

# Load environment
source /scratch/phys/sin/sethih1/venv/masque_env/bin/activate

# Create output directory
mkdir -p "$OUTPUT_DIR"
mkdir -p /scratch/work/sethih1/slurm_logs_planar_again

echo "============================================"
echo "NPZ to HDF5 Conversion"
echo "============================================"
echo "Input base dir:  $BASE_NPZ_DIR"
echo "Output dir:      $OUTPUT_DIR"
echo "Circle radius:   $CIRCLE_RADIUS"
echo "Compression:     $COMPRESSION (level $COMPRESSION_LEVEL)"
echo "============================================"

# Function to convert a single split
convert_split() {
    local split=$1
    local input_path="${BASE_NPZ_DIR}/${split}"
    local output_path="${OUTPUT_DIR}/${split}.h5"
    
    if [ -d "$input_path" ]; then
        echo ""
        echo ">>> Converting ${split}..."
        echo "    Input:  $input_path"
        echo "    Output: $output_path"
        
        python /scratch/work/sethih1/Multimodal_TERS/scripts/npz_to_hdf5_converter.py \
            --input_dir "$input_path" \
            --output "$output_path" \
            --circle_radius $CIRCLE_RADIUS \
            --no-sg_ch \
            --compression $COMPRESSION \
            --compression_level $COMPRESSION_LEVEL
        
        echo ">>> Done with ${split}"
    else
        echo ">>> Skipping ${split} (directory not found: $input_path)"
    fi
}

# Check if specific split was requested
if [ -n "$1" ]; then
    # Convert only the specified split
    convert_split "$1"
else
    # Convert all splits: train, val, test
    for split in train val test; do
        convert_split "$split"
    done
fi

echo ""
echo "============================================"
echo "All conversions complete!"
echo "Output files in: $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"/*.h5 2>/dev/null || echo "No .h5 files found"
echo "============================================"

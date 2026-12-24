#!/bin/bash
# Post-job step for monochromatization: regenerate the gnuplot residual + spectrum PDFs
# from mono's output (residual.txt, spectra.txt / spectra_raw.txt) in the job workdir.
source myenv.sh
cd "$1"
gnuplot "$CDI_DIR/gnuplot_script/plot_residual.plt"
gnuplot "$CDI_DIR/gnuplot_script/plot_hj_spectrum.plt"
#!/usr/bin/env bash
# Run Demucs, Basic Pitch and Whisper on <song dir>/chorus.wav.
# Usage: bash scripts/process_chorus.sh work/chorus/code_monkey   (from the project root)
set -euo pipefail
eval "$(conda shell.bash hook)"; conda activate mir
C=${1:-work/chorus}
python -m demucs --two-stems=vocals -n htdemucs $C/chorus.wav -o $C/
basic-pitch --model-serialization onnx $C/ $C/htdemucs/chorus/vocals.wav
whisper $C/htdemucs/chorus/vocals.wav --model medium --word_timestamps True \
        --output_format json --output_dir $C/
echo
echo "Next (by hand):"
echo "  1. Fix $C/vocals_basic_pitch.mid in MuseScore -> save as $C/chorus_melody.mid"
echo "  2. Fix lyrics from $C/vocals.json -> save as $C/chorus_lyrics.txt"
echo "  3. python scripts/analyze_chorus.py $C/chorus.wav $C/chorus_melody.mid $C/B_info.json"

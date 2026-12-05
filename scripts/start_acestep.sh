#!/usr/bin/env bash
# Start the ACE-Step 1.5 Gradio UI on port 7860 (forward the port in VS Code, open http://localhost:7860).
# ffmpeg comes from the mir conda env (symlinked into ~/.local/ffmpeg-bin) so MP3 export works.
export PATH=$HOME/.local/ffmpeg-bin:$PATH
cd ~/ACE-Step-1.5
exec .venv/bin/python -m acestep.acestep_v15_pipeline --port 7860 --server-name 127.0.0.1 \
    --init_service true --config_path "${1:-acestep-v15-sft}" --init_llm false \
    --allowed-path /home/r14943173/dmir_final

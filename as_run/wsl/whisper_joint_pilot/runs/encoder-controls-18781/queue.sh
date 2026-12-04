set -euo pipefail
cd /home/dfli/18781/whisper_joint_pilot
controls=runs/encoder-controls-18781
confirm=runs/joint-confirmation-18781-18783
py=.pilot-venv/bin/python
while [[ ! -s "$confirm/evaluation_paths.json" ]]; do sleep 30; done
echo "Queueing encoder fits after frozen-gate confirmation at $(date -Is)"
flock /tmp/whisper_18781_gpu.lock env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 "$py" scripts/run_encoder_controls.py train-evaluate
native=runs/proposal-sequence-18781/pooled-native-lora-test/summary.json
while ! "$py" -c 'import json,sys,pathlib;p=pathlib.Path(sys.argv[1]);sys.exit(not (p.is_file() and json.loads(p.read_text()).get("status")=="complete"))' "$native"; do sleep 30; done
"$py" scripts/run_encoder_controls.py analyze
echo "Verified both encoder comparisons at $(date -Is)"

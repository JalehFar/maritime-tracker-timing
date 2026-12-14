# Maritime tracker timing

This package compares UETrack RGB, UETrack RGB-T, ViPT, SDSTrack, COAST, and COAST with the motion decoder. It runs one tracker per process with batch size 1, 100 warm-up updates, and 1,000 timed updates per scope.

## Setup

Install Python 3.11 or 3.12 and a compatible PyTorch and torchvision pair. For Jetson, use versions supported by the installed JetPack and architecture. Install the pip dependencies with `python3 -m pip install -r requirements.txt`. A JetPack OpenCV build can supply the `cv2` import when the pip wheel is unavailable.

Check out the author repositories at the exact revisions in [upstreams.json](upstreams.json) into the named subdirectories of `authors/`. Install their inference dependencies, including CLIP for UETrack. See [Third-party notices](THIRD_PARTY.md).

Obtain the matching inference artifacts through an approved private transfer. The installer checks every SHA-256 against the [manifest](weights/manifest.json).

```sh
python3 fetch_weights.py --from-directory /path/to/approved-assets
```

## Run and return the results

```sh
./run_timing.sh --author-root ./authors --device auto --out ./results
```

Use `--device cuda` for NVIDIA CUDA or `--device cpu` for CPU, including Apple Silicon. Auto selects CUDA when available and CPU otherwise. Other accelerator backends are outside this runner's device options. CPU worker processes use two PyTorch threads and one OpenCV thread.

The default 12-frame sequence is synthetic. For box agreement against the A5000, use the same authorized original clip and the six corresponding reference CSVs:

```sh
./run_timing.sh --author-root ./authors --sequence /path/to/timing-clip \
  --reference /path/to/a5000-reference --device auto --out ./results
```

Send back **results/JETSON_RESULTS.md** and **results/JETSON_RESULTS.csv**. They report the selected device, network-only and end-to-end timing, median and p90 latency, FPS, and box deviation when matching references are supplied. NVIDIA CUDA runs also report peak allocated and reserved memory. JetPack, CUDA, TensorRT, PyTorch, power mode, and clock evidence are recorded where available. TensorRT is recorded for provenance and inference uses eager PyTorch.

Network-only uses the prepared template and search tensors. End-to-end includes crop preparation, device transfer, scene preparation where applicable, tracking, and post-processing. It starts with decoded frames and excludes disk decoding and sequence initialization. Recordings, A5000 reference files for the original clip, and checkpoint files are transferred separately.

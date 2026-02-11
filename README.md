# Gen-AI Investigator

A command-line tool for detecting AI-generated images and videos using Hugging Face detection models.

## Dependencies

### System Requirements
* **FFmpeg**: Required for video frame extraction and duration probing.
  * Ensure `ffmpeg` and `ffprobe` are in your system's PATH.

### Python Libraries
* `gradio_client`: For interfacing with Hugging Face Spaces.
* `argparse`, `json`, `os`, `subprocess`, `mimetypes`, `time`, `datetime`: Standard library components.

Install the external dependency via pip:
```bash
pip install gradio_client
```

## Usage

### Image Analysis
```bash
python genai-investigator.py --file path/to/image.jpg
```

### Video Analysis
```bash
python genai-investigator.py --file path/to/video.mp4 --level standard
```

### Arguments
* `-f, --file`: Path to the media file (image or video).
* `-k, --apikey`: (Optional) Hugging Face API token.
* `-o, --output`: Output format (`human` or `json`). Defaults to `human`.
* `-l, --level`: Video sampling density (`fast`, `standard`, `deep`). Defaults to `standard`.
* `--samples`: Manual override for the number of frames to sample from a video.
* `--fallback`: **Opt-in.** Enables automatic failover to a cluster of fallback models if the primary model fails.
* `--debug`: Prints raw request/response payloads and processing steps.

## Technical Details

### Detection Engine
The script defaults to using your private clone or the `Ateeqq/ai-image-detector` model. It passes local files to the Hugging Face Space via the Gradio API.

### Multi-Tier Fallback Cluster
When the `--fallback` flag is used, the script employs a tiered failover system:
1. **Tier 0 (Private)**: Your personal duplicated Space (if configured).
2. **Tier 1 (Primary)**: The original community-standard model.
3. **Tier 2 (Failover)**: A cluster of verified models including `FaceOnLive`, `umm-maybe`, and `cvdetectors`.

The script automatically handles various API response formats, including structured JSON and plain-text sentences, using an agnostic parsing engine.

### Video Sampling Logic
For video files, the script:
1. Probes the video duration using `ffprobe`.
2. Calculates evenly spaced timestamps based on the sampling level:
   - **fast**: 4 samples
   - **standard**: 12 samples
   - **deep**: 24 samples
3. Extracts individual frames at those timestamps using `ffmpeg`.
4. **Early Exit**: If any single sample returns AI confidence > 90%, the analysis terminates immediately to report a positive AI verdict.
5. **Aggregation**: If early exit is not triggered, it averages the confidence scores across all samples to produce the final verdict.

### Output Formats
- **Human**: A formatted summary including the verdict, confidence percentage, and sample count.
- **JSON**: A structured object containing file path, media type, timestamp, verdict, confidence, and samples analyzed.

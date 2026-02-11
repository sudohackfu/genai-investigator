# Gen-AI Investigator

A command-line tool for detecting AI-generated images and videos using a resilient cluster of Hugging Face detection models.

## Dependencies

### 1. FFmpeg & ffprobe
Required for video frame extraction and duration probing. Ensure they are in your system's PATH.

**Installation Methods:**
*   **Windows (Chocolatey):** `choco install ffmpeg`
*   **Windows (Scoop):** `scoop install ffmpeg`
*   **macOS (Homebrew):** `brew install ffmpeg`
*   **Linux (apt):** `sudo apt update && sudo apt install ffmpeg`
*   **Manual:** Download binaries from [ffmpeg.org](https://ffmpeg.org/download.html) and add the `bin` folder to your PATH.

### 2. Python Libraries
Install the required Gradio client:
```bash
pip install gradio_client
```

## Usage

### Basic Analysis
```bash
# Analyze an image (uses Ateeqq primary node)
python genai-investigator.py -f path/to/image.jpg

# Analyze a video (uses standard sampling)
python genai-investigator.py -f path/to/video.mp4
```

### Advanced Selection
```bash
# Select a specific node (e.g., the clone for ultimate redundancy)
python genai-investigator.py -f path/to/media.jpg --model clone

# Deep analysis with high sampling density
python genai-investigator.py -f path/to/video.mp4 --level deep
```

### Arguments
*   `-f, --file`: **Required.** Path to the media file.
*   `-k, --apikey`: (Optional) Hugging Face API token. **Highly recommended for video scans** to prevent IP-based rate limiting.
*   `-o, --output`: Output format (`human` or `json`).
*   `-l, --level`: Video sampling density (`fast`, `standard`, `deep`).
*   `--model`: Select a specific model alias (bypasses automatic failover).
*   `--debug`: Enable verbose logs for API payloads and confidence breakdowns.

## Authentication & Rate Limiting
While this tool works without a key for public models, providing a **Hugging Face API Token** (`-k`) is recommended for stability:
*   **Prevent Throttling:** Video analysis performs multiple rapid API calls (up to 24 per file). Anonymous requests are frequently rate-limited by IP.
*   **Authenticated Priority:** Faster response times and higher reliability during peak traffic.

You can generate a free token at: [hf.co/settings/tokens](https://huggingface.co/settings/tokens)

## Technical Details

### Model Intelligence Cluster
The tool employs a tiered failover system to ensure reliability. Grades reflect the model's accuracy (Quality) and the node's uptime probability (Availability).

| Alias | Node Type | Quality | Availability | Best For... |
| :--- | :--- | :---: | :---: | :--- |
| **ateeqq** | Primary | A | B | Modern artifacts and SOTA SigLIP accuracy. |
| **faceonlive** | Failover | B+ | A- | Deepfake detection with high uptime. |
| **maybe** | Failover | B | B+ | Artistic imagery and older generative styles. |
| **cvdetectors**| Failover | A- | C | Robust detection of diffusion noise. |
| **clone** | Redundancy| A | S | Private clone of Ateeqq. Ultimate backup. |

**Grade Legend:**
*   **Quality Grade:** Reflects model architecture and accuracy. **A** uses SOTA SigLIP (catches Flux/MJv6); **B** uses classic ViT (good for older styles).
*   **Availability Grade:** Reflects uptime and deletion risk. **S** is private/permanent; **A** is organization-backed; **C** is a high-risk individual project.

### Smart Waiting & Failover
*   **Failover Mode:** By default, the script skips nodes that are sleeping or building to maintain speed. It will only wait if it reaches the final redundancy node (the clone).
*   **Patience Loop:** When a manual node is selected or the clone is reached, the script will proactively wait up to 3 minutes for the Space to "wake up" and initialize.
*   **Agnostic Parsing:** The engine handles various response formats, including structured JSON classification and plain-text sentence verdicts.

## License
MIT

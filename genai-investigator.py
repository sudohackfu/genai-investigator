import argparse
import json
import os
import subprocess
import mimetypes
import time
from datetime import datetime
from gradio_client import Client, handle_file

# --- Reliability Matrix ---
IMAGE_MODELS = [{"id": "Ateeqq/ai-image-detector", "param": "image_pil", "label_map": ["ai"]}]
VIDEO_MODELS = [{"id": "Ateeqq/ai-image-detector", "param": "image_pil", "label_map": ["ai"]}]

# --- Helpers ---

def get_video_duration(file_path, debug=False):
    """Uses ffprobe to extract duration from local file."""
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', file_path]
    try:
        duration = float(subprocess.check_output(cmd).decode().strip())
        if debug: print(f"[DEBUG] FFPROBE DURATION: {duration}s")
        return duration
    except Exception as e:
        if debug: print(f"[DEBUG] FFPROBE ERROR: {e}")
        return None

def extract_frame(file_path, start_time, output_path, debug=False):
    """Extracts a high-quality single frame for analysis."""
    cmd = ['ffmpeg', '-y', '-ss', str(start_time), '-i', file_path, '-vframes', '1', '-q:v', '2', output_path]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if debug: print(f"[DEBUG] FFMPEG FRAME CREATED: {output_path}")
        return True
    except Exception as e:
        if debug: print(f"[DEBUG] FFMPEG FRAME ERROR: {e}")
        return False

# --- Core Detection Engine ---

def parse_agnostic(result, label_map, debug=False):
    """Parses Ateeqq's specific lowercase 'hum'/'ai' structure."""
    if isinstance(result, dict) and 'confidences' in result:
        label = str(result.get('label', '')).lower()
        conf_list = result.get('confidences', [])
        
        if debug:
            print("[DEBUG] Confidence Breakdown:")
            for c in conf_list:
                print(f"  - {c['label']}: {c['confidence']:.4f}")
        
        ai_conf = next((c['confidence'] for c in conf_list if any(x in c['label'].lower() for x in label_map)), 0)
        is_ai = any(x in label for x in label_map)
        
        return {"is_ai": is_ai, "confidence": ai_conf if is_ai else (1 - ai_conf)}
    return None

def run_detection(models, file_path, hf_token=None, is_video=False, timestamp=0, debug=False):
    """Recursive fallback loop with full debug logging."""
    for model in models:
        current_input = file_path
        temp_frame = None
        
        if is_video:
            temp_frame = f"tmp_frame_{timestamp:.1f}.jpg"
            if not extract_frame(file_path, timestamp, temp_frame, debug): continue
            current_input = temp_frame

        if debug: print(f"\n{'='*20} ANALYZING: {model['id']} {'='*20}")
        try:
            start_time = time.time()
            client = Client(model['id'], token=hf_token)
            
            payload = {model['param']: handle_file(current_input)}
            
            if debug:
                print(f"[DEBUG] >>> REQUEST JSON (to {model['id']}):")
                debug_payload = {k: (v.__dict__ if hasattr(v, '__dict__') else str(v)) for k, v in payload.items()}
                print(json.dumps(debug_payload, indent=2))
            
            result = client.predict(**payload, api_name="/predict")
            latency = time.time() - start_time
            
            if debug:
                print(f"[DEBUG] <<< RESPONSE JSON (Latency: {latency:.2f}s):")
                print(json.dumps(result, indent=2, default=lambda x: str(x)))
            
            if temp_frame and os.path.exists(temp_frame): os.remove(temp_frame)

            parsed = parse_agnostic(result, model['label_map'], debug)
            if parsed:
                if debug: print(f"[DEBUG] VERDICT: is_ai={parsed['is_ai']}, conf={parsed['confidence']:.4f}")
                return parsed

        except Exception as e:
            if temp_frame and os.path.exists(temp_frame): os.remove(temp_frame)
            if debug: print(f"[DEBUG] !!! EXCEPTION in {model['id']}: {str(e)}")
            continue
            
    return {"error": "Detection failed."}

# --- Main CLI ---

def main():
    parser = argparse.ArgumentParser(description="Gen-AI Investigator: Local Media AI Detection")
    parser.add_argument("-f", "--file", required=True, help="Local path to image or video")
    parser.add_argument("-k", "--apikey", help="Hugging Face API Token")
    parser.add_argument("-o", "--output", choices=["human", "json"], default="human")
    parser.add_argument("-t", "--type", choices=["pic", "video"])
    parser.add_argument("-l", "--level", choices=["fast", "standard", "deep"], default="standard", help="Sampling density level")
    parser.add_argument("--samples", type=int, help="Manual override: exact number of samples to take")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug output")

    args = parser.parse_args()
    
    if not os.path.exists(args.file):
        print(f"[-] Error: File not found: {args.file}")
        return

    # MIME Identification
    mime_type, _ = mimetypes.guess_type(args.file)
    ext = os.path.splitext(args.file.lower())[1]
    is_video = (args.type == "video") or (mime_type and mime_type.startswith("video")) or (ext in {'.mp4', '.mov', '.avi', '.mkv', '.webm'})
    
    report = {
        "file": args.file, 
        "type": "video" if is_video else "image", 
        "timestamp": datetime.now().isoformat()
    }

    if not is_video:
        res = run_detection(IMAGE_MODELS, args.file, args.apikey, debug=args.debug)
        if "error" in res:
            print(f"[-] Error: {res['error']}")
            return
        report.update({"verdict": "AI" if res['is_ai'] else "Human", "confidence": res['confidence'], "samples": 1})
    else:
        duration = get_video_duration(args.file, debug=args.debug)
        if duration is None:
            print("[-] Error: ffprobe failed. Ensure FFmpeg is installed.")
            return

        # Handle sampling levels
        level_map = {"fast": 4, "standard": 12, "deep": 24}
        sample_count = args.samples if args.samples else level_map[args.level]
        
        print(f"[*] Starting Video Analysis ({duration:.1f}s) | Level: {args.level.upper()} ({sample_count} samples)")
        samples = []
        
        # Calculate interval based on total samples
        interval = duration / sample_count if sample_count > 0 else 0
        for i in range(sample_count):
            ts = i * interval
            if args.debug: 
                print(f"\n[*] Processing Sample {i+1}/{sample_count} at {ts:.1f}s...")
            else: 
                print(f"[*] Analyzing video sample {i+1}/{sample_count}...", end="\r")
            
            res = run_detection(VIDEO_MODELS, args.file, args.apikey, is_video=True, timestamp=ts, debug=args.debug)
            
            if "error" not in res:
                samples.append(res)
                # Fail-fast: If 90%+ AI, no need to check others
                if res['confidence'] > 0.9 and res['is_ai']:
                    if args.debug: print(f"\n[!] High-Confidence AI found. Aborting early.")
                    break

        if not samples:
            print("\n[-] Error: All samples failed.")
            return

        avg_conf = sum(s['confidence'] if s.get('is_ai') else (1 - s['confidence']) for s in samples) / len(samples)
        is_ai = avg_conf > 0.5
        report.update({
            "verdict": "AI" if is_ai else "Human", 
            "confidence": avg_conf if is_ai else (1 - avg_conf), 
            "samples_analyzed": len(samples)
        })
        print("\r" + " " * 60 + "\r", end="")

    if args.output == "json":
        print(json.dumps(report, indent=4))
    else:
        print(f"\n{'='*10} Gen-AI Investigator Report {'='*10}")
        print(f"File    : {report['file']}")
        print(f"Verdict : {'[!] AI-GENERATED' if report['verdict'] == 'AI' else '[+] HUMAN / NATURAL'}")
        print(f"Confidence : {report['confidence']:.2%}")
        print(f"Samples : {report.get('samples_analyzed', 1)}")
        print(f"============================================\n")

if __name__ == "__main__":
    main()

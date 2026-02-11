import argparse
import json
import os
import subprocess
import mimetypes
import time
import re
import sys
import urllib.request
from datetime import datetime
from gradio_client import Client, handle_file

# --- Global Cache for Node Status ---
VERIFIED_NODES = set()

# --- Model Intelligence Cluster ---
MODEL_REGISTRY = [
    {
        "alias": "ateeqq",
        "id": "Ateeqq/ai-image-detector",
        "param": "image_pil",
        "label_map": ["ai"],
        "grade": "A/B",
        "desc": "Original SigLIP node. Best for overall accuracy and modern artifacts."
    },
    {
        "alias": "faceonlive",
        "id": "FaceOnLive/Deepfake-Detector",
        "param": "image",
        "label_map": ["fake"],
        "grade": "B+/A-",
        "desc": "Organization-backed node. High stability; specialized in deepfake detection."
    },
    {
        "alias": "maybe",
        "id": "umm-maybe/AI-image-detector",
        "param": "image",
        "label_map": ["ai", "artificial"],
        "grade": "B/B+",
        "desc": "Classic ViT node. Best for artistic imagery and early generative styles."
    },
    {
        "alias": "cvdetectors",
        "id": "cvdetectors/ai-image-detector",
        "param": "image",
        "label_map": ["ai", "fake"],
        "grade": "A-/C",
        "desc": "Smogy-based model. Robust detection of diffusion and noise artifacts."
    },
    {
        "alias": "clone",
        "id": "sudohackfu/ai-image-detector",
        "param": "image_pil",
        "label_map": ["ai"],
        "grade": "A/S",
        "desc": "Clone of Ateeqq. Ultimate redundancy. May take ~1 minute to initiate if sleeping."
    }
]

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

def ensure_node_ready(repo_id, wait_permitted=False, hf_token=None, debug=False):
    """
    Checks Space stage and returns a categorical status:
    READY, SKIP, or TERMINAL
    """
    if repo_id in VERIFIED_NODES:
        return "READY"

    url = f"https://huggingface.co/api/spaces/{repo_id}"
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    
    start_time = time.time()
    timeout = 180 # 3 minutes
    
    while True:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode())
                runtime = data.get("runtime", {})
                stage = runtime.get("stage", "UNKNOWN")
                
                if stage == "RUNNING":
                    if debug: print(f"\n[DEBUG] Node {repo_id} is RUNNING.")
                    # Clear the "Waking up..." line before returning
                    print(" " * 80, end="\r")
                    VERIFIED_NODES.add(repo_id)
                    return "READY"
                
                # TERMINAL STATES (Direct failures)
                if stage in ["PAUSED", "RUNTIME_ERROR", "BUILD_ERROR", "CONFIG_ERROR", "NO_APP_FILE", "DELETING"]:
                    print(f"\n[-] Node {repo_id} is in terminal failure state: {stage}")
                    return "TERMINAL"
                
                # WAITABLE STATES (Transitions)
                # Includes SLEEPING, BUILDING, RUNNING_BUILDING, STARTING, RUNNING_APP_STARTING, etc.
                if not wait_permitted:
                    if debug: print(f"\n[DEBUG] Node {repo_id} is {stage}. Skipping.")
                    return "SKIP"
                
                elapsed = int(time.time() - start_time)
                if elapsed > timeout:
                    print(f"\n[-] Timeout: Node {repo_id} failed to wake up after {timeout}s.")
                    return "TERMINAL"
                
                print(f"[*] Node {repo_id} is {stage}. Waking up... ({elapsed}s elapsed)  ", end="\r")
                time.sleep(10)
                continue
                
        except urllib.error.HTTPError as e:
            if e.code == 401:
                print(f"\n[-] Error: Unauthorized access to {repo_id}. Check API Key.")
            elif e.code == 404:
                print(f"\n[-] Error: Node {repo_id} not found (404).")
            return "TERMINAL"
        except Exception as e:
            if debug: print(f"\n[DEBUG] Status check failed: {e}")
            return "TERMINAL"

# --- Core Detection Engine ---

def parse_agnostic(result, label_map, debug=False):
    """Parses multiple result formats: Strings, Flat Dicts, and Nested Gradio Lists."""
    if isinstance(result, str):
        res_lower = result.lower()
        is_ai = any(kw.lower() in res_lower for kw in label_map)
        matches = re.findall(r"0\.\d+|1\.0|\d+%", res_lower)
        confidence = 0.0
        if matches:
            val = matches[0]
            confidence = float(val.strip('%')) / 100.0 if '%' in val else float(val)
        return {"is_ai": is_ai, "confidence": confidence if is_ai else (1 - confidence)}

    if isinstance(result, dict):
        if 'confidences' in result:
            label = str(result.get('label', '')).lower()
            conf_list = result.get('confidences', [])
            ai_conf = next((c['confidence'] for c in conf_list if any(x in c['label'].lower() for x in label_map)), 0)
            is_ai = any(x in label for x in label_map)
            return {"is_ai": is_ai, "confidence": ai_conf if is_ai else (1 - ai_conf)}
        
        try:
            norm_results = {str(k).lower(): v for k, v in result.items()}
            ai_key = next((k for k in norm_results if any(x in k for x in label_map)), None)
            winner_key = max(norm_results, key=norm_results.get)
            is_ai = any(x in winner_key for x in label_map)
            confidence = norm_results.get(ai_key, 0) if ai_key else 0
            return {"is_ai": is_ai, "confidence": confidence if is_ai else (1 - confidence)}
        except: pass
    return None

def run_detection(models, file_path, hf_token=None, is_video=False, timestamp=0, debug=False, is_manual=False):
    """Recursive fallback loop with proactive health checks."""
    for i, model in enumerate(models):
        # Patience Logic: Wait if it's a manual selection OR the last node (Clone)
        should_wait = is_manual or (i == len(models) - 1)
        
        status = ensure_node_ready(model['id'], wait_permitted=should_wait, hf_token=hf_token, debug=debug)
        
        if status == "TERMINAL":
            if is_manual:
                print(f"[-] Manual node {model['alias']} is in terminal failure. Aborting.")
                sys.exit(1)
            continue
        
        if status == "SKIP":
            continue

        current_input = file_path
        temp_frame = None
        if is_video:
            temp_frame = f"tmp_frame_{timestamp:.1f}.jpg"
            if not extract_frame(file_path, timestamp, temp_frame, debug): continue
            current_input = temp_frame

        try:
            client = Client(model['id'], token=hf_token)
            payload = {model['param']: handle_file(current_input)}
            result = client.predict(**payload, api_name="/predict")
            
            if temp_frame and os.path.exists(temp_frame): os.remove(temp_frame)
            parsed = parse_agnostic(result, model['label_map'], debug)
            if parsed:
                parsed["node_used"] = model['alias']
                return parsed

        except Exception as e:
            if temp_frame and os.path.exists(temp_frame): os.remove(temp_frame)
            if debug: print(f"[DEBUG] Prediction failed on {model['id']}: {e}")
            if is_manual:
                print(f"[-] Error: Manual node failed to respond. Aborting.")
                sys.exit(1)
            continue
            
    return {"error": "All available nodes failed or were unreachable."}

# --- Main CLI ---

class CustomParser(argparse.ArgumentParser):
    def format_help(self):
        base_help = super().format_help()
        model_table = "\nAvailable Models (Failover Priority):\n"
        model_table += f"  {'ALIAS':<12} {'GRADE':<8} {'CAPABILITIES'}\n"
        for m in MODEL_REGISTRY:
            model_table += f"  {m['alias']:<12} {m['grade']:<8} {m['desc']}\n"
        return base_help + model_table

def main():
    parser = CustomParser(description="Gen-AI Investigator: Local Media AI Detection")
    parser.add_argument("-f", "--file", required=True, help="Local path to image or video")
    parser.add_argument("-k", "--apikey", help="Hugging Face API Token")
    parser.add_argument("-o", "--output", choices=["human", "json"], default="human")
    parser.add_argument("-t", "--type", choices=["pic", "video"])
    parser.add_argument("-l", "--level", choices=["fast", "standard", "deep"], default="standard", help="Sampling density level")
    parser.add_argument("--samples", type=int, help="Manual override for sample count")
    parser.add_argument("--model", help="Specify a single model alias to use (bypass failover)")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug output")

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()
    if not os.path.exists(args.file):
        print(f"[-] Error: File not found: {args.file}")
        return

    mime_type, _ = mimetypes.guess_type(args.file)
    ext = os.path.splitext(args.file.lower())[1]
    is_video = (args.type == "video") or (mime_type and mime_type.startswith("video")) or (ext in {'.mp4', '.mov', '.avi', '.mkv', '.webm'})
    
    is_manual = False
    if args.model:
        selected = next((m for m in MODEL_REGISTRY if m['alias'] == args.model.lower()), None)
        if not selected:
            print(f"[-] Error: Invalid model alias '{args.model}'.")
            return
        active_models = [selected]
        is_manual = True
    else:
        active_models = MODEL_REGISTRY

    if is_video and not args.apikey:
        print("[!] Warning: No API key provided. Intensive video scans may be rate-limited by Hugging Face.")

    report = {"file": args.file, "type": "video" if is_video else "image", "timestamp": datetime.now().isoformat()}

    if not is_video:
        res = run_detection(active_models, args.file, args.apikey, debug=args.debug, is_manual=is_manual)
        if "error" in res:
            print(f"[-] Error: {res['error']}")
            return
        report.update({"verdict": "AI" if res['is_ai'] else "Human", "confidence": res['confidence'], "node": res['node_used']})
    else:
        duration = get_video_duration(args.file, debug=args.debug)
        if duration is None: return

        level_map = {"fast": 4, "standard": 12, "deep": 24}
        sample_count = args.samples if args.samples else level_map[args.level]
        
        print(f"[*] Starting Video Analysis ({duration:.1f}s) | Level: {args.level.upper()} ({sample_count} samples)")
        samples = []
        interval = duration / sample_count if sample_count > 0 else 0
        for i in range(sample_count):
            ts = i * interval
            print(f"[*] Analyzing sample {i+1}/{sample_count}... ", end="\r")
            res = run_detection(active_models, args.file, args.apikey, is_video=True, timestamp=ts, debug=args.debug, is_manual=is_manual)
            
            if "error" in res:
                print(f"\n[-] Error: Detection failed on sample {i+1}. Stopping scan.")
                print(f"[-] Reason: {res['error']}")
                return

            samples.append(res)
            if res['confidence'] > 0.9 and res['is_ai']: break

        avg_conf = sum(s['confidence'] if s.get('is_ai') else (1 - s['confidence']) for s in samples) / len(samples)
        is_ai = avg_conf > 0.5
        report.update({
            "verdict": "AI" if is_ai else "Human", 
            "confidence": avg_conf if is_ai else (1 - avg_conf), 
            "samples_analyzed": len(samples),
            "node": samples[0]['node_used']
        })
        print("\r" + " " * 60 + "\r", end="")

    if args.output == "json":
        print(json.dumps(report, indent=4))
    else:
        print(f"\n{'='*10} Gen-AI Investigator Report {'='*10}")
        print(f"File    : {report['file']}")
        print(f"Verdict : {'[!] AI-GENERATED' if report['verdict'] == 'AI' else '[+] HUMAN / NATURAL'}")
        print(f"Confidence : {report['confidence']:.2%}")
        print(f"Node    : {report['node']}")
        print(f"Samples : {report.get('samples_analyzed', report.get('samples', 1))}")
        print(f"============================================\n")

if __name__ == "__main__":
    main()

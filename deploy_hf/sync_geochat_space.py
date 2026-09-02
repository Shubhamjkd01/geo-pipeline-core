"""1-Click Hugging Face Space Sync Script for GeoChat-7B.

Usage:
    python deploy_hf/sync_geochat_space.py <YOUR_GEOCHAT_SPACE_REPO_ID>
Example:
    python deploy_hf/sync_geochat_space.py Shubham0328an/SatQuery-geochat-service
"""
import os
import sys
import subprocess
import shutil

SPACE_REPO_URL = "https://Shubham0328an:{token}@huggingface.co/spaces/{repo_id}"
LOCAL_SRC_FOLDER = os.path.abspath("deploy_hf/geochat_gradio")
TMP_CLONE_DIR = os.path.abspath("deploy_hf/_tmp_geochat_clone")


def clean_tmp_dir(path: str):
    if os.path.exists(path):
        subprocess.run(f'rmdir /s /q "{path}"', shell=True, capture_output=True)


def sync_geochat_space(repo_id: str, hf_token: str = None):
    token = hf_token or os.getenv("HF_TOKEN")
    if not token and os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                if line.startswith("HF_TOKEN="):
                    token = line.strip().split("=", 1)[1]

    if not token:
        print("Error: No HF_TOKEN found in arguments, environment, or .env file.")
        return

    authenticated_url = SPACE_REPO_URL.format(token=token, repo_id=repo_id)

    clean_tmp_dir(TMP_CLONE_DIR)

    print(f"1. Cloning GeoChat Space: {repo_id}...")
    subprocess.run(["git", "clone", "--depth", "1", authenticated_url, TMP_CLONE_DIR], check=True)

    print(f"2. Copying updated files from {LOCAL_SRC_FOLDER}...")
    for filename in ["app.py", "requirements.txt"]:
        src_file = os.path.join(LOCAL_SRC_FOLDER, filename)
        dst_file = os.path.join(TMP_CLONE_DIR, filename)
        if os.path.exists(src_file):
            shutil.copy2(src_file, dst_file)
            print(f"   - Copied {filename}")

    print("3. Committing and pushing GeoChat Space to Hugging Face...")
    subprocess.run(["git", "config", "user.name", "SatQuery Deployer"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "config", "user.email", "deployer@satquery.local"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "add", "app.py", "requirements.txt"], cwd=TMP_CLONE_DIR, check=True)

    status_proc = subprocess.run(["git", "status", "--porcelain"], cwd=TMP_CLONE_DIR, capture_output=True, text=True)
    if status_proc.stdout.strip():
        subprocess.run(["git", "commit", "-m", "Automated GeoChat-7B VLM service deployment from SatQuery"], cwd=TMP_CLONE_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=TMP_CLONE_DIR, check=True)
        print("Pushed GeoChat-7B changes to Hugging Face successfully!")
    else:
        print("No new changes to push (Space is already up-to-date).")

    clean_tmp_dir(TMP_CLONE_DIR)
    print("==================================================================")
    print(f"[SUCCESS] GeoChat-7B Space ({repo_id}) updated & restarted!")
    print("==================================================================")


if __name__ == "__main__":
    target_repo = sys.argv[1] if len(sys.argv) > 1 else "Shubham0328an/SatQuery-geochat-service"
    sync_geochat_space(target_repo)

"""1-Click Hugging Face Space Code Sync Script using Git.

Run this script anytime you want to push code changes to your Hugging Face Space directly:
    python deploy_hf/sync_space.py
"""
import os
import sys
import subprocess
import shutil

SPACE_REPO_URL = "https://Shubham0328an:{token}@huggingface.co/spaces/Shubham0328an/SatQuery-bifold-service"
LOCAL_SRC_FOLDER = os.path.abspath("deploy_hf/bifold_gradio")
TMP_CLONE_DIR = os.path.abspath("deploy_hf/_tmp_space_clone")


def clean_tmp_dir(path: str):
    if os.path.exists(path):
        subprocess.run(f'rmdir /s /q "{path}"', shell=True, capture_output=True)


def sync_to_huggingface(hf_token: str = None):
    token = hf_token or os.getenv("HF_TOKEN")
    if not token and os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                if line.startswith("HF_TOKEN="):
                    token = line.strip().split("=", 1)[1]

    if not token:
        print("Error: No HF_TOKEN found in arguments, environment, or .env file.")
        return

    authenticated_url = SPACE_REPO_URL.format(token=token)

    clean_tmp_dir(TMP_CLONE_DIR)

    print("1. Cloning space repository from Hugging Face...")
    subprocess.run(["git", "clone", "--depth", "1", authenticated_url, TMP_CLONE_DIR], check=True)

    print(f"2. Copying updated files from {LOCAL_SRC_FOLDER}...")
    for filename in ["app.py", "requirements.txt"]:
        src_file = os.path.join(LOCAL_SRC_FOLDER, filename)
        dst_file = os.path.join(TMP_CLONE_DIR, filename)
        if os.path.exists(src_file):
            shutil.copy2(src_file, dst_file)
            print(f"   - Copied {filename}")

    print("3. Committing and pushing to Hugging Face...")
    subprocess.run(["git", "config", "user.name", "SatQuery Deployer"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "config", "user.email", "deployer@satquery.local"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "add", "app.py", "requirements.txt"], cwd=TMP_CLONE_DIR, check=True)

    status_proc = subprocess.run(["git", "status", "--porcelain"], cwd=TMP_CLONE_DIR, capture_output=True, text=True)
    if status_proc.stdout.strip():
        subprocess.run(["git", "commit", "-m", "Automated clean PyTorch BIFOLD update from SatQuery"], cwd=TMP_CLONE_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=TMP_CLONE_DIR, check=True)
        print("Pushed changes to Hugging Face successfully!")
    else:
        print("No new changes to push (Space is already up-to-date).")

    clean_tmp_dir(TMP_CLONE_DIR)
    print("==================================================================")
    print("[SUCCESS] Your Hugging Face Space has been updated & restarted!")
    print("URL: https://shubham0328an-satquery-bifold-service.hf.space")
    print("==================================================================")


if __name__ == "__main__":
    cli_token = sys.argv[1] if len(sys.argv) > 1 else None
    sync_to_huggingface(cli_token)

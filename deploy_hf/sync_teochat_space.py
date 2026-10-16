"""1-Click Hugging Face Space Code Sync Script for TEOChat Bi-Temporal Service.

Usage:
    python deploy_hf/sync_teochat_space.py
"""
import os
import sys
import subprocess
import shutil

SPACE_REPO_URL = "https://Shubham0328an:{token}@huggingface.co/spaces/Shubham0328an/SatQuery-TEOChat-Service"
LOCAL_SRC_FOLDER = os.path.abspath("deploy_hf/teochat_gradio")
TMP_CLONE_DIR = os.path.abspath("deploy_hf/_tmp_teochat_sync")


def clean_tmp_dir(path: str):
    if os.path.exists(path):
        subprocess.run(f'rmdir /s /q "{path}"', shell=True, capture_output=True)


def sync_teochat_space(hf_token: str = None):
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

    print("1. Cloning TEOChat space repository from Hugging Face...")
    subprocess.run(["git", "clone", "--depth", "1", authenticated_url, TMP_CLONE_DIR], check=True)

    print(f"2. Copying updated files from {LOCAL_SRC_FOLDER}...")
    for filename in ["app.py", "requirements.txt"]:
        src_file = os.path.join(LOCAL_SRC_FOLDER, filename)
        dst_file = os.path.join(TMP_CLONE_DIR, filename)
        if os.path.exists(src_file):
            shutil.copy2(src_file, dst_file)
            print(f"   - Copied {filename}")

    src_videollava = os.path.join(LOCAL_SRC_FOLDER, "videollava")
    dst_videollava = os.path.join(TMP_CLONE_DIR, "videollava")
    if os.path.exists(src_videollava):
        shutil.copytree(src_videollava, dst_videollava, dirs_exist_ok=True)
        print("   - Copied videollava package")

    print("3. Committing and pushing to Hugging Face...")
    subprocess.run(["git", "config", "user.name", "SatQuery Deployer"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "config", "user.email", "deployer@satquery.local"], cwd=TMP_CLONE_DIR, check=True)
    subprocess.run(["git", "add", "."], cwd=TMP_CLONE_DIR, check=True)

    status_out = subprocess.run(["git", "status", "--porcelain"], cwd=TMP_CLONE_DIR, capture_output=True, text=True)
    if not status_out.stdout.strip():
        print("Everything up-to-date! No changes to commit.")
    else:
        subprocess.run(["git", "commit", "-m", "Deploy SatQuery TEOChat Bi-Temporal Service"], cwd=TMP_CLONE_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=TMP_CLONE_DIR, check=True)
        print("Successfully activated and deployed TEOChat to Hugging Face Space!")
        print("Live Space URL: https://huggingface.co/spaces/Shubham0328an/SatQuery-TEOChat-Service")
        print("Direct API Endpoint: https://shubham0328an-satquery-teochat-service.hf.space/change_vqa")

    clean_tmp_dir(TMP_CLONE_DIR)


if __name__ == "__main__":
    sync_teochat_space()

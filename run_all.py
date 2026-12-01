import subprocess
import sys

def run(cmd):
    print(f"\n>>> {cmd}")
    result = subprocess.run([sys.executable] + cmd.split(), check=True)
    return result

if __name__ == "__main__":
    run("update_data.py")
    run("train_model_v3.py")
    run("predict_game_v3.py")

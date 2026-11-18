"""Run a pipeline command once for each configuration file of a folder.

Usage: python test_runner.py [config_folder] [command]
Paths in the configurations are relative to the parent folder of the project, where the commands are run.
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def run_tests(config_dir, command):
    config_files = sorted(path for path in config_dir.glob('*.ini') if path.is_file())
    if not config_files:
        print(f"No configuration file found in '{config_dir}'.")
        return

    print(f"Found {len(config_files)} configuration files.\n")
    succeeded = 0
    for index, config_file in enumerate(config_files, start=1):
        print(f"[{index}/{len(config_files)}] {config_file.name} | command: {command}")
        result = subprocess.run([sys.executable, str(BASE_DIR / 'main.py'), str(config_file.resolve()), command],
                                cwd=BASE_DIR.parent, text=True, capture_output=True)
        if result.returncode == 0:
            print("   SUCCESS")
            succeeded += 1
        else:
            print(f"   FAILED (exit code {result.returncode})\n{result.stderr.strip()}")

    print(f"\nSucceeded: {succeeded} | Failed: {len(config_files) - succeeded} | Total: {len(config_files)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config_dir', nargs='?', type=Path, default=BASE_DIR / 'generated_configs')
    parser.add_argument('command', nargs='?', default='train_discriminator')
    arguments = parser.parse_args()
    run_tests(arguments.config_dir, arguments.command)

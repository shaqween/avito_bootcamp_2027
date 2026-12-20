"""Replay the fourth, targeted review experiment. The verified v3 is kept separately."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
import os

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-cache',action='store_true')
    q=p.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    def run(*args):
        subprocess.run([sys.executable,*args],check=True)
    run('run_v3.py','--reviewed',*(['--reuse-cache'] if q.reuse_cache else []))
    run('llm_audit.py','--base','results/answer_v3_reviewed.csv','--apply','llm_review_v4.csv','--output','results/answer_v4_reviewed.csv')
    shutil.copyfile('results/answer_v4_reviewed.csv','results/answer.csv')
    run('evaluate.py','--data','upload/test.csv','--predictions','results/answer.csv')
if __name__=='__main__': main()

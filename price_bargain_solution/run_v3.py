"""Train and reproduce the improved CPU pipeline, optionally refit on train+val."""
import argparse,subprocess,sys,os,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STAGES=[
    ('experiment_v3.py','extra_selected.pkl','results/answer_v3_model.csv'),
    ('boundary.py','boundary_result.pkl','results/answer_v3_boundary.csv'),
    ('rule_boost.py','rules_selected.pkl','results/answer_v3_rules.csv'),
    ('boundary_prior.py','prior_selected.pkl','results/answer_v3_prior.csv'),
    ('specialize.py','special_selected.pkl','results/answer_v3_special.csv'),
    ('max_offer.py','max_offer_result.pkl','results/answer_v3_auto.csv'),
]
EXTRA=['extra_cv.pkl','extra_selected.pkl','boundary_result.pkl','rules_features.pkl','rules_selected.pkl',
       'boundary_prior_features.pkl','prior_selected.pkl','special_scores.pkl','special_selected.pkl',
       'max_offer_result.pkl','v3_full_raw.pkl','v3_full_selected.pkl']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='Refit v3 ensemble on train+val with fixed original validation parameters')
    p.add_argument('--reviewed',action='store_true',help='Replay recorded LLM-assisted review of the original test only')
    p.add_argument('--reuse-cache',action='store_true',help='Reuse artifacts only for identical input files')
    a=p.parse_args();os.chdir(ROOT)
    def run(script,*args):
        print('>>>',script,*args,flush=True)
        subprocess.run([sys.executable,script,*args],check=True)
    # run.py verifies cached input fingerprints.
    oldflags=(['--reuse-cache'] if a.reuse_cache else [])+([] if a.reviewed else ['--model-only'])
    if not a.reuse_cache or not Path('selected_scores.pkl').exists():
        for f in EXTRA:Path(f).unlink(missing_ok=True)
    run('run.py',*oldflags)
    for script,*outputs in STAGES:
        if a.reuse_cache and all(Path(f).exists() for f in outputs):continue
        run(script)
    if a.full:
        if not (a.reuse_cache and Path('v3_full_selected.pkl').exists() and Path('results/answer_v3_full.csv').exists()):
            run('full_v3.py')
        final='results/answer_v3_full.csv'
    else:
        final='results/answer_v3_auto.csv'
    if a.reviewed:
        run('llm_audit.py','--base','results/answer_v2.csv','--apply','llm_review_v3.csv','--output','results/answer_v3_reviewed.csv')
        final='results/answer_v3_reviewed.csv'
    shutil.copyfile(final,'results/answer.csv')
    run('evaluate.py','--data','upload/test.csv','--predictions','results/answer.csv')
    run('evaluate.py','--data','upload/val.csv','--predictions','results/val_predictions_v3_max.csv','--output','results/validation_v3_recomputed.json')
    print('Saved results/answer.csv from',final)
if __name__=='__main__':main()

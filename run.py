"""Configurable entry point around preserved experimental engines."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['feedback', 'no-feedback', 'test'])
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', type=Path, help='Frozen final policy for test mode')
    parser.add_argument('--baseline-policy', type=Path, help='Optional initial policy JSON')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.model_root = args.model_root.resolve()
    args.output = args.output.resolve()
    if args.output.exists(): parser.error('Output must be a new directory')
    for name in ['train.json', 'validate.json'] + (['test.json'] if args.mode == 'test' else []):
        if not (args.data_root / name).is_file(): parser.error('Missing annotation: '+name)
    if not (args.data_root / 'imgs').is_dir(): parser.error('Missing imgs directory')
    if not (args.model_root / 'config.json').is_file(): parser.error('Missing model config.json')
    for attr in ['policy', 'baseline_policy']:
        path = getattr(args, attr)
        if path:
            value = json.loads(path.read_text(encoding='utf-8'))
            if (not isinstance(value, dict) or set(value) != {'answer_instruction','revision_instruction'}
                or any(not isinstance(v,str) or not v.strip() for v in value.values())):
                parser.error('Invalid policy JSON')
            setattr(args, attr, path.resolve())
    if args.mode == 'test' and not args.policy: parser.error('--policy required for test')
    if args.check_only:
        print('Paths and policy format checked. No model loaded; annotation/image validity not yet evaluated.')
        return
    name = 'pilot_no_feedback.py' if args.mode == 'no-feedback' else 'pilot_v2.py'
    engine = ROOT / 'engine' / name
    text = engine.read_text(encoding='utf-8')
    if args.mode == 'test':
        start = text.index('    policy = dict(INITIAL)')
        end = text.index('\nif __name__ == "__main__":', start)
        tail = '''    test = prepare_split("test.json", "test", 200)
    if {r["group_id"] for r in test} & {r["group_id"] for r in dev + val}:
        raise ValueError("Cross-split image ID overlap")
    if image_hashes(test) & image_hashes(dev + val):
        raise ValueError("Cross-split image hash overlap")
    baseline = json.loads(BASELINE_POLICY.read_text(encoding="utf-8")) if BASELINE_POLICY else dict(INITIAL)
    frozen = json.loads(FROZEN_POLICY.read_text(encoding="utf-8"))
    save(OUT / "test_manifest.json", test)
    save(OUT / "frozen_policy.json", frozen)
    save(OUT / "initial_policy.json", baseline)
    a, before = evaluate(baseline, test, "initial_test")
    b, after = evaluate(frozen, test, "final_test")
    corrected = [x["id"] for x,y in zip(before,after) if x["prediction"]!=x["reference"] and y["prediction"]==y["reference"]]
    regressed = [x["id"] for x,y in zip(before,after) if x["prediction"]==x["reference"] and y["prediction"]!=y["reference"]]
    save(OUT / "test_summary.json", {"test_n":len(test), "initial_accuracy":a,
        "final_accuracy":b, "gain_percentage_points":100*(b-a), "corrected_count":len(corrected),
        "regressed_count":len(regressed), "corrected_ids":corrected,"regressed_ids":regressed,
        "calls":calls,"test_evaluated":True,"source_policy":str(FROZEN_POLICY)})
'''
        text = text[:start] + tail + text[end:]
        text = text.replace('pilot_v2; validation selection only; no test evaluation',
                            'configurable frozen-policy test; baseline recomputed')
    tree = ast.parse(text, filename=str(engine))
    # Remove fixed path assignments and the original __main__ invocation.
    path_names = {'BASE','DATA','MODEL','WORK','OUT'}
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id in path_names for t in node.targets)
    ) and not (isinstance(node,ast.If) and '__name__' in ast.unparse(node.test))]
    namespace = {'__name__':'rsi_engine', '__file__':str(engine), 'BASE':args.data_root.parent,
                 'DATA':args.data_root, 'MODEL':args.model_root, 'WORK':ROOT, 'OUT':args.output,
                 'FROZEN_POLICY':args.policy, 'BASELINE_POLICY':args.baseline_policy}
    exec(compile(tree, str(engine), 'exec'), namespace)
    try:
        namespace['main']()
    finally:
        if args.output.is_dir():
            def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
            provenance = {'mode':args.mode, 'engine':name, 'engine_sha256':digest(engine),
                'data_root':str(args.data_root),'model_root':str(args.model_root),
                'policy_sha256':digest(args.policy) if args.policy else None,
                'annotation_sha256':{n:digest(args.data_root/n) for n in ['train.json','validate.json']+
                                     (['test.json'] if args.mode=='test' else [])},
                'note':'Original records preserved. Test mode recomputes baseline; no baseline reuse.'}
            (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')

if __name__ == '__main__': main()

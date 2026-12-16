"""Test bookkeeping with a stub grader; no simulator or model required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCORE = Path(__file__).resolve().parents[1] / 'rl' / 'score.py'


class ScoreTest(unittest.TestCase):
    def test_sample_order_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'phy_chip_env.py').write_text('''SCORER_SEMANTICS="stub"
class Result(dict):
    def to_event(self): return self

def score(fam, targets, text, timeout_s):
    if text == "error": raise RuntimeError("stub failure")
    ok = text == "pass"
    return Result(all_specs_met=ok, reward=float(ok), simulated=True, anticheat_blocked=False)
''')
            # Isolate this CLI's aggregation from both real scorer backends.
            (p / 'score.py').write_bytes(SCORE.read_bytes())
            (p / 'phychip_v12.py').write_text('from phy_chip_env import score as score_v12\n')
            def put(name, rows):
                (p/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            put('tasks', [dict(id=i,circuit_id='x',target_measurements={}) for i in ['a','b']])
            args=[sys.executable,str(p/'score.py'),'--tasks','tasks','--gen','gen','--out','out.jsonl','--procs','1']
            rows=[dict(id='a',sample=1,completion='pass'),dict(id='a',sample=0,completion='error')]
            put('gen', rows)
            subprocess.run(args, cwd=p, check=True, capture_output=True)
            d=json.loads((p/'out.summary.json').read_text())
            self.assertEqual([d[k] for k in ['pass_first','pass_any','missing_tasks','scorer_errors']], [0,1,1,1])
            for invalid in [[],rows[:1],rows+rows[:1]]:
                put('gen', invalid)
                self.assertNotEqual(subprocess.run(args,cwd=p,capture_output=True).returncode,0)

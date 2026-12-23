import unittest,tempfile
from pathlib import Path
import numpy as np
import yaml
from ccg.campaign import plan
from ccg.tgs.teacher import Teacher,refresh

class PaperProtocol(unittest.TestCase):
    def test_paper_plan(self):
        spec=yaml.safe_load(Path('configs/study/protocol.yaml').read_text())
        with tempfile.TemporaryDirectory() as d:p=plan(spec,d)
        self.assertEqual(len(p['runs']),110)
        self.assertEqual(sum(r['gpu_math']=='frozen' for r in p['runs']),54)
        self.assertEqual(len({(r['label'],r['seed']) for r in p['runs']}),110)
        self.assertEqual(sum(r['label']=='sfl' for r in p['runs']),10)
        self.assertEqual({r['config']['updates'] for r in p['runs']},{4577})
        self.assertEqual({r['primary'] for r in p['runs'] if r['label'] in ('uniform','two_stage')},{'tgs'})
    def test_refresh_keeps_exclusion_immutable(self):
        class Fixture:
            counts={}
            def generate(self,ids,seen):
                start=len(seen);rows=[dict(token=start+i) for i in range(len(ids))]
                seen.update(range(start,start+len(ids)))
                return rows,dict(unique=len(ids))
        t=Teacher('two_stage',0);forbidden={'heldout'}
        for i in range(2):
            rows,stats=refresh(t,Fixture(),forbidden,lambda rows,offset:([5]*len(rows),2500*len(rows)))
            self.assertEqual(forbidden,{'heldout'})
            self.assertEqual(len(rows),256)
            self.assertEqual(stats['screen_requested_episodes'],20000)
if __name__=='__main__':unittest.main()

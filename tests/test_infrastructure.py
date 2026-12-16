import tempfile,unittest
from pathlib import Path
import numpy as np
from ccg.curation.learning_bands import Replay
from ccg.utils.checkpoints import milestones,commit,restore,decode_memory,UNIT
from ccg.utils.storage import append,rollback
from ccg.utils.interactions import Tracker
from ccg.experiment import plan
from ccg.analyze import aggregate,curves,stats
from ccg.train import normalize

class Infrastructure(unittest.TestCase):
    def test_milestones(self):
        m=milestones(4577,50000000,300000000)
        self.assertEqual(list(sorted(m)),[0,763,1526,2289,3052,3815,4577])
        self.assertEqual(m[4577],300000000)
        self.assertEqual(normalize('g12',0)['updates'],4577)
    def test_tracking(self):
        t=Tracker();t.add('ppo',UNIT);t.add('mutation_screen',100,125);t.add('confirmation',300,350);t.add('evaluation',500,600)
        b=t.report()
        self.assertEqual(b['training_requested'],UNIT+100)
        self.assertEqual(b['training_executed'],UNIT+125)
        self.assertEqual(b['total_executed'],UNIT+125+350+600)
    def test_resume_atomic_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for x in ('metrics','audits','checkpoints'):(root/x).mkdir()
            row=dict(wall_map=[[False]*13 for _ in range(13)],agent_pos=[0,0],goal_pos=[1,1],agent_dir=1,width=13,height=13)
            memory=Replay();memory.rows=[row];memory.p=np.array([.8],np.float32)
            log=root/'metrics'/'training.jsonl'
            append(log,dict(update=1));commit(root,dict(update=1,cycle=1),b'one',memory,{'0'*64})
            append(log,dict(update=2));commit(root,dict(update=2,cycle=2),b'two',memory,{'0'*64,'1'*64})
            (root/'checkpoints'/'u00002.safetensors').write_bytes(b'uncommitted')
            (root/'checkpoints'/'resume.zip').write_bytes(b'corrupt')
            meta,solver,blob,seen=restore(root)
            self.assertEqual((meta['update'],solver,seen),(1,b'one',{'0'*64}))
            m=Replay();decode_memory(blob,m);self.assertEqual(m.rows,[row]);np.testing.assert_equal(m.p,memory.p)
            rollback(root,meta)
            self.assertEqual(len(log.read_text().splitlines()),1)
            self.assertFalse((root/'checkpoints'/'u00002.safetensors').exists())
            self.assertEqual(restore(root)[1],b'one')
    def test_experiment_plan(self):
        p=plan(dict(name='test',seeds=[1,2],updates=11,methods=[dict(name='uniform'),dict(name='two_stage')]))
        self.assertEqual([(r['seed'],r['label']) for r in p['runs']],[(1,'uniform'),(1,'two_stage'),(2,'uniform'),(2,'two_stage')])
        self.assertEqual(p['runs'][0]['config']['updates'],11)
    def test_analysis(self):
        a=[]
        for label,delta in [('sfl',0),('g12',.1)]:
            for seed in range(2):
                for i in [0,1]:
                    a.append(dict(label=label,seed=seed,dataset='ds',method=label,target_steps=i*UNIT,update=i,
                        ppo_steps=i*UNIT,training_requested=i*100000,training_executed=i*110000,
                        wall_seconds=1+i*3,mean_success=.2+.4*i+delta))
        summary,paired=aggregate(a,'sfl')
        row=next(r for r in paired if r['metric']=='mean_success' and r['update']==1)
        self.assertAlmostEqual(row['mean'],.1);self.assertEqual(row['n'],2)
        runs=[dict(label=l,seed=s,dataset='ds',points=[r for r in a if r['label']==l and r['seed']==s]) for l in ['sfl','g12'] for s in range(2)]
        auc,cross,curves_rows,pa=curves(runs,'sfl',[.5,.9])
        self.assertAlmostEqual(next(x for x in pa if x['axis']=='ppo_steps')['mean'],.1)
        self.assertTrue(any(not x['reached'] for x in cross))
        self.assertIsNone(stats([1])['ci95_low'])
if __name__=='__main__':unittest.main()

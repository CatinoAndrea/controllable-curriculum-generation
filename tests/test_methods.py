import unittest
import numpy as np
from ued.core.utility import learnability,unbiased_learnability,lower_tail,empirical_cvar
from ued.curation.learning_bands import Bands,Replay,rank_replay,select
from ued.curation.sfl import select as sfl
from ued.generation.procedural.targets import actions
from ued.tgs.teacher import Teacher,prior
from ued.generation.g12 import mutate
from ued.core.levels import identity,solvable

class Methods(unittest.TestCase):
    def test_utility(self):
        np.testing.assert_allclose(learnability([0,.5,1]),[0,.25,0])
        self.assertAlmostEqual(unbiased_learnability(50,100),25/99)
        value,ids=lower_tail([.2,.1,.4],[.9,.3,.7],.5)
        self.assertEqual(value,.3);np.testing.assert_equal(ids,[1])
        self.assertAlmostEqual(empirical_cvar([0,.5,1],.5),1/6)
    def test_bands(self):
        self.assertEqual(Bands().counts(1000),(150,700,150))
        self.assertEqual(Bands(0,.85,.15).counts(1000),(0,850,150))
        self.assertEqual(Bands(0,1,0).counts(1000),(0,1000,0))
        rows=list(range(1000));p=np.linspace(0,1,1000)
        memory=Replay()
        chosen,meta=select(rows,p,Bands(),memory,lambda *x: self.fail("Empty memory"),np.random.default_rng(1))
        self.assertEqual(len(chosen),1000);self.assertEqual(meta['replay_fallback'],150)
        self.assertGreater(len(memory.rows),0)
        for ranking in ('F_MAX','DELTA_L','CURRENT_L'):
            self.assertEqual(set(rank_replay([.9,.8,.7],[.3,.5,.69],[0,1,2],ranking)),{0,1})
        self.assertEqual(len(sfl(rows,p)[0]),1000)
    def test_targets(self):
        catalog=actions();self.assertEqual(len(catalog),48)
        self.assertEqual(np.bincount([a['metric_id'] for a in catalog]).tolist(),[17,11,6,8,6])
        self.assertAlmostEqual(prior().sum(),1)
        t=Teacher('two_stage',0);first,_=t.allocate()
        self.assertEqual(np.bincount(first).tolist(),[5]*48)
        second,q=t.allocate(first,[0]*240);self.assertEqual(len(second),1760);np.testing.assert_allclose(q,prior())
        second,q=t.allocate(first,[5 if x==0 else 0 for x in first]);self.assertGreater(q[0],.85)
        u=Teacher('uniform',0);ids,q=u.allocate();self.assertEqual(len(ids),2000);np.testing.assert_allclose(q,prior())
    def test_g12(self):
        r=dict(wall_map=[[False]*13 for _ in range(13)],agent_pos=[0,0],goal_pos=[12,12],agent_dir=0,width=13,height=13)
        self.assertTrue(solvable(r))
        rows=[r]*1000;p=[.5]*1000;p[0]=1.
        def screen(req):return [5]*len(req),len(req)*2500
        def confirm(req):return [100,50],50000
        out,stats,audit=mutate(rows,p,42,0,screen,confirm)
        self.assertEqual(stats['changed'],1);self.assertEqual(stats['improved'],1)
        self.assertEqual(len(audit[0]['nodes']),32);self.assertEqual(audit[0]['winner'],0)
        self.assertNotEqual(identity(out[0]),identity(r));self.assertEqual(identity(out[1]),identity(r))
        self.assertAlmostEqual(stats['delta_mean_L'],25/99000)
        self.assertEqual(stats['screen_requested_episodes'],320)
if __name__=='__main__':unittest.main()

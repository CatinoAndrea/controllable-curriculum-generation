import unittest
import numpy as np
from ccg.tgs.consolidation import curate
from ccg.curation.learning_bands import Replay
from ccg.train import normalize
from ccg.tgs.teacher import Teacher,refresh

class Consolidation(unittest.TestCase):
    def test_config(self):
        for seed in range(5):
            a=normalize('two_stage',seed);b=normalize('two_stage_consolidation',seed)
            self.assertEqual(b.pop('consolidation_ranking'),'CURRENT_L')
            self.assertEqual(a,dict(b,method='two_stage'))
        self.assertEqual(normalize('two_stage_consolidation',0,replay_ranking='F_MAX')['consolidation_ranking'],'F_MAX')
        a=Teacher('two_stage',1);b=Teacher('two_stage_consolidation',1)
        ids,_=a.allocate();self.assertEqual(ids,b.allocate()[0])
        self.assertEqual(a.allocate(ids,[5]*240),b.allocate(ids,[5]*240))
    def test_replay(self):
        board=np.zeros((13,13),int);board[0,0]=3;board[12,12]=4
        row=dict(board=board,agent_dir=0)
        rows=[row]*2000;k=np.array([5]*1000+[8]*750+[7]*250)
        m=Replay();rng=np.random.default_rng(3)
        selected,replay,p,info=curate(rows,k,m,lambda *args:self.fail('empty memory'),rng)
        self.assertEqual(len(selected),256)
        self.assertEqual(info['replay_fallback'],38)
        self.assertEqual(len(m.rows),256)
        np.testing.assert_allclose(m.p,.8)
        np.testing.assert_allclose(p[:218],.5)
        np.testing.assert_allclose(p[218:],.7)
        selected,replay,p,info=curate(rows,k,m,lambda rows,chunk:([.3]*len(rows),len(rows)*2500),rng)
        self.assertEqual(len(selected),218)
        self.assertEqual(len(replay),38)
        self.assertEqual(info['replay_real'],38)
        self.assertEqual(info['replay_fallback'],0)
        self.assertEqual(len(m.rows),512)
        self.assertEqual(info['replay_steps'],256*2500)


    def test_current_l_priority(self):
        board=np.zeros((13,13),int);board[0,0]=3;board[12,12]=4
        row=dict(board=board,agent_dir=0)
        rows=[row]*2000;k=np.array([5]*1000+[8]*750+[7]*250)
        m=Replay();m.rows=list(range(100));m.p=np.full(100,.8,np.float32)
        rng=np.random.default_rng(12)
        _,replay,_,info=curate(rows,k,m,lambda rows,chunk:([.1 if i<50 else .5 for i in rows],len(rows)*2500),rng)
        self.assertEqual(len(replay),38)
        self.assertTrue(all(i>=50 for i in replay))
        self.assertEqual(info['replay_ranking'],'CURRENT_L')

if __name__=='__main__':unittest.main()

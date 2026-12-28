"""Cross-path regression cases for the integrated Planner."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import path_matrix as pm
import ifsim as s


def predict(route, integrated=True, **kw):
    opts = dict(pm.cases[route],integrated=integrated)
    opts.update(kw)
    return s.predict(pm.M,s.Plan(),prompt=16,output=4,device=pm.B,**opts)


class Unified(unittest.TestCase):

    def test_evidence(self):
        from ifsim.planner.evidence import missing
        for mode in ("shadow","charge"):
            x=predict("continuous",dict(ledger=dict(mode=mode,launch_us=2),contract=True))
            rule=dict(capability="launch",request="one",phase="prefill")
            self.assertFalse(list(missing(x.pricing,[dict(rule,level="observed")])))
            self.assertEqual(bool(list(missing(x.pricing,[rule]))),mode=="shadow")
            self.assertTrue(list(missing(x.pricing,[dict(rule,request="absent")])))

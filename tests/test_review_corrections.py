import importlib.util
from pathlib import Path
import unittest
import sys
p=Path(__file__).resolve().parents[1]/'scripts/stage2_jev_engine.py'
spec=importlib.util.spec_from_file_location('engine',p)
e=importlib.util.module_from_spec(spec);sys.modules[spec.name]=e;spec.loader.exec_module(e)
def facts(**kw):
    base=dict(op_id=1,stage1_route='MODEL_SAFETY_NET',p_oof=.7,emergency=False,pcs='0FT00ZZ',dx_hist=frozenset(),dx_30d=frozenset(),dx_90d=frozenset(),drugs_hist=frozenset(),drugs_7d=frozenset(),iv_route_known=True,iv_drugs_7d=frozenset())
    base.update(kw);return e.Facts(**base)
class RoutingTests(unittest.TestCase):
    def test_unresolved_model_flag(self):
        r=e.triage(facts());self.assertEqual(r.track,e.Track.YELLOW)
        self.assertTrue(r.needs_confirmation);self.assertFalse(any('Proceed to surgery' in x for x in r.destination))
    def test_emergency_separate(self):
        r=e.triage(facts(emergency=True));self.assertTrue(r.priority.startswith('EMERGENCY'))
    def test_active_acs_not_bypassed(self):
        r=e.triage(facts(pcs='08B00ZZ',dx_hist=frozenset({'I21'}),dx_30d=frozenset({'I21'})))
        self.assertEqual(r.track,e.Track.RED)
    def test_missing_creatinine_prevents_routine_green(self):
        r=e.triage(facts(dx_hist=frozenset({'I10'})))
        self.assertEqual(r.track,e.Track.YELLOW);self.assertTrue(r.data_gaps)
    def test_cardiac_out_of_scope(self):
        self.assertEqual(e.triage(facts(pcs='02B00ZZ')).track,e.Track.OUT_OF_SCOPE)
if __name__=='__main__': unittest.main()

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stationary_import import import_with_stationary_audit


class StationaryImportTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(session='arbitrary',station_id='stop',start_time_ns=10**18,duration_ns=12*10**9)
        self.args = SimpleNamespace(auto_stationary_crop=True,trim_start=0.,trim_end=0.,maximum_duration=0.,
            temporal_window=.5,minimum_temporal_windows=3,minimum_range=1.5,maximum_range=100.,
            minimum_temporal_fraction=.5,voxel_size=.05,require_extended_fields=True)
        self.detail = dict(candidate_voxels=1000,points=20,temporal_windows=21,
            first_kept_time_ns=10**18,last_kept_time_ns=10**18+10**10,source_provenance={'bag':'same'})
        self.revised = dict(self.detail,points=500,temporal_windows=5,last_kept_time_ns=10**18+2400000000)
        self.decision = dict(decision='trim',reason='proven prefix',interval=dict(start_s=0.,end_s=2.45))
        self.calls=[]

    def importer(self,record,args,uri):
        self.calls.append(copy.copy(args))
        detail = self.detail if len(self.calls)==1 else self.revised
        return np.zeros(detail['points']),copy.deepcopy(detail)

    def run_import(self):
        with patch('stationary_import.raw_frames',return_value=iter(())), \
             patch('stationary_interval.analyze_stationary_interval',return_value=self.decision):
            # Use a generator, as the actual reader supplies a closable stream.
            with patch('stationary_import.raw_frames',side_effect=lambda *args:(x for x in ())):
                return import_with_stationary_audit(self.record,self.args,'uri',self.importer)

    def test_proven_prefix_reimports_before_evidence_and_retains_identity(self):
        old=vars(self.args).copy()
        cloud,detail=self.run_import()
        self.assertEqual(len(cloud),500)
        self.assertTrue(detail['automatic_stationary_selection']['applied'])
        self.assertEqual(detail['source_provenance'],self.detail['source_provenance'])
        self.assertEqual(detail['last_kept_time_ns'],self.revised['last_kept_time_ns'])
        self.assertEqual(vars(self.args),old)
        changed={k for k in old if vars(self.calls[1])[k]!=old[k]}
        self.assertEqual(changed,{'maximum_duration'})

    def test_uncertain_keeps_original_without_claiming_crop(self):
        self.decision=dict(decision='uncertain',reason='weak geometry',interval=None)
        cloud,detail=self.run_import()
        self.assertEqual(len(cloud),20);self.assertEqual(len(self.calls),1)
        self.assertFalse(detail['automatic_stationary_selection']['applied'])

    def test_healthy_or_explicitly_disabled_does_not_scan_again(self):
        for mode in ('healthy','off'):
            with self.subTest(mode=mode):
                self.calls=[]
                if mode=='healthy':self.detail['points']=101
                else:self.detail['points']=20;self.args.auto_stationary_crop=False
                with patch('stationary_import.raw_frames',side_effect=AssertionError('must not scan')):
                    import_with_stationary_audit(self.record,self.args,'uri',self.importer)
                self.assertEqual(len(self.calls),1)

    def test_interval_must_respect_user_time_crop(self):
        self.args.maximum_duration=2.
        with self.assertRaisesRegex(ValueError,'escapes'):self.run_import()

    def test_source_change_wrong_interval_and_insufficient_windows_rejected(self):
        original=copy.deepcopy(self.revised)
        for field,value in [('source_provenance',{'bag':'other'}),('temporal_windows',4),
                            ('last_kept_time_ns',10**18+3*10**9)]:
            with self.subTest(field=field):
                self.calls=[];self.revised=copy.deepcopy(original);self.revised[field]=value
                with self.assertRaises(ValueError):self.run_import()


if __name__=='__main__':unittest.main()

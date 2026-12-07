import copy
import contextlib
import importlib.util
import json
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODULE=Path(__file__).resolve().parents[1]/'gnss_station_anchors.py'
sys.path.insert(0, str(MODULE.parent))
spec=importlib.util.spec_from_file_location('gnss_anchor_under_test',MODULE)
anchor=importlib.util.module_from_spec(spec);spec.loader.exec_module(anchor)


def nmea(latitude=31.,longitude=121.,height=20.,quality=4,age=1.,hdop=.7):
    def dm(value):
        degrees=math.floor(abs(value));return f'{degrees*100+(abs(value)-degrees)*60:013.8f}'
    body=f'GPGGA,123456.00,{dm(latitude)},{"S" if latitude<0 else "N"},{dm(longitude)},{"W" if longitude<0 else "E"},{quality},30,{hdop},10.000,M,{height-10.:.6f},M,{age},0000'
    checksum=0
    for c in body:checksum^=ord(c)
    return f'${body}*{checksum:02X}'


def samples(count=6,quality=4,latitude=31.,longitude=121.):
    result=[]
    for i in range(count):
        t=(i+1)*10**9;raw=nmea(latitude,longitude,quality=quality)
        q={'receipt_ns':t,'gga_quality':quality,'valid':True,'rtk_fixed':quality==4,
           'rtk_float':quality==5,'stale':False,'checksum_valid':True,'syntax_valid':True,
           'driver_accepted':True,'hdop':.7,'differential_age_s':1.,'raw_sentence':raw}
        result.extend([{'kind':'fix','stamp_ns':t,'bag_receipt_ns':t,'latitude':latitude,'longitude':longitude,'altitude':20.,'status':2},
                       {'kind':'quality','stamp_ns':t,'bag_receipt_ns':t,'quality':q},
                       {'kind':'raw','stamp_ns':t,'bag_receipt_ns':t,'sentence':raw}])
    return result


class GnssStationAnchorTests(unittest.TestCase):
    def setUp(self):
        self.record={'session':'run05_rtk','station_id':'S0000','bag':'/unused/bag','physical_station_id':'run05/S0000'}
        self.processing={'first_kept_time_ns':10**9,'last_kept_time_ns':6*10**9}
        self.config={'datum':'WGS84','datum_confirmed':True}

    def run_samples(self,values,**config):
        return anchor.aggregate_station_samples(self.record,self.processing,{**self.config,**config},values)

    def test_fixed_and_unknown_lever_arm(self):
        result=self.run_samples(samples())
        self.assertTrue(result['eligible']);self.assertEqual(result['counts']['fixed_accepted'],6)
        self.assertAlmostEqual(result['latitude_deg'],31.,places=7)
        self.assertAlmostEqual(result['ellipsoid_height_m'],20.,places=6)

    def test_cgcs2000_extraction_retains_datum_epoch_and_service_source(self):
        source={'provider': 'synthetic CGCS2000 test feed'}
        result=self.run_samples(samples(), datum='CGCS2000', datum_reference_epoch=2000.0, datum_source=source)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['datum'], 'CGCS2000')
        self.assertEqual(result['datum_reference_epoch'], 2000.0)
        self.assertEqual(result['datum_source'], source)
        self.assertIn('CGCS2000', result['scatter']['method'])
        self.assertAlmostEqual(result['ellipsoid_height_m'], 20., places=6)
        for changes in ({'datum_reference_epoch': None}, {'datum_reference_epoch': 2005.0},
                        {'datum_source': None}, {'ellipsoid': 'WGS84'}):
            config=dict(datum='CGCS2000', datum_reference_epoch=2000.0, datum_source=source, **{})
            config.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                anchor.validate_config(config)

    def test_status_two_float_not_fixed(self):
        result=self.run_samples(samples(quality=5))
        self.assertFalse(result['eligible']);self.assertEqual(result['counts']['fixed_accepted'],0)

    def test_each_required_quality_guard(self):
        for field in ['valid','rtk_fixed','checksum_valid','syntax_valid','driver_accepted','stale']:
            with self.subTest(field=field):
                values=samples()
                for s in values:
                    if s['kind']=='quality':s['quality'][field]=(field=='stale')
                self.assertFalse(self.run_samples(values)['eligible'])

    def test_bad_raw_checksum_cannot_be_saved_by_quality(self):
        values=samples()
        for s in values:
            if s['kind']=='raw':s['sentence']=s['sentence'][:-2]+'FF'
        result=self.run_samples(values)
        self.assertFalse(result['eligible']);self.assertEqual(result['counts']['fixed_accepted'],0)

    def test_exact_stamp_and_duplicate_guards(self):
        values=samples()
        for s in values:
            if s['kind']=='raw':s['stamp_ns']+=1
        self.assertFalse(self.run_samples(values)['eligible'])
        self.assertFalse(self.run_samples(samples()+[s for s in samples() if s['kind']=='fix'])['eligible'])

    def test_final_crop_and_bag_receipt_both_apply(self):
        values=samples();self.processing['first_kept_time_ns']=3*10**9
        result=self.run_samples(values)
        self.assertEqual(result['counts']['fixed_accepted'],4);self.assertFalse(result['eligible'])
        self.processing['first_kept_time_ns']=10**9
        for s in values:s['bag_receipt_ns']=7*10**9
        self.assertEqual(self.run_samples(values)['counts']['fixed_accepted'],0)

    def test_quality_ratio_counts_invalid_epochs(self):
        values=samples()
        for s in values:
            if s['kind']=='quality' and s['stamp_ns']<=2*10**9:s['quality']['stale']=True
        result=self.run_samples(values)
        self.assertAlmostEqual(result['counts']['fixed_ratio'],4/6)
        self.assertIn('insufficient_fixed_ratio',result['reasons'])

    def test_hdop_age_and_raw_coordinate_binding(self):
        for kind in ('age','hdop','coordinate'):
            values=samples()
            for s in values:
                if kind=='age' and s['kind']=='quality':s['quality']['differential_age_s']=4.
                if kind=='hdop' and s['kind']=='quality':s['quality']['hdop']=3.
                if kind=='coordinate' and s['kind']=='fix':s['latitude']+=.00001
            self.assertFalse(self.run_samples(values)['eligible'])

    def test_horizontal_and_vertical_scatter(self):
        for vertical in (False,True):
            values=[]
            for i in range(6):
                group=samples(1,latitude=31.+(i*1e-5 if not vertical else 0))
                for s in group:
                    s['stamp_ns']=s['bag_receipt_ns']=(i+1)*10**9
                    if s['kind']=='quality':s['quality']['receipt_ns']=s['stamp_ns']
                    if vertical:
                        raw=nmea(height=20.+i)
                        if s['kind']=='fix':s['altitude']=20.+i
                        if s['kind']=='raw':s['sentence']=raw
                        if s['kind']=='quality':s['quality']['raw_sentence']=raw
                values+=group
            result=self.run_samples(values)
            self.assertIn(('vertical' if vertical else 'horizontal')+'_scatter_exceeded',result['reasons'])

    def test_antimeridian_aggregation(self):
        values=samples(longitude=179.99999999)
        for s in values[9:]:
            if s['kind']=='fix':s['longitude']=-179.99999999
            if s['kind']=='raw':s['sentence']=nmea(longitude=-179.99999999)
            if s['kind']=='quality':s['quality']['raw_sentence']=nmea(longitude=-179.99999999)
        result=self.run_samples(values)
        self.assertTrue(result['eligible']);self.assertGreater(abs(result['longitude_deg']),179.99)

    def test_insufficient_span_and_unconfirmed_datum(self):
        values=samples()
        for s in values:
            s['stamp_ns']=s['bag_receipt_ns']=10**9+(s['stamp_ns']//10**9)*10**8
            if s['kind']=='quality':s['quality']['receipt_ns']=s['stamp_ns']
        self.assertIn('insufficient_fixed_span',self.run_samples(values)['reasons'])
        self.assertIn('datum_not_confirmed',self.run_samples(samples(),datum_confirmed=False)['reasons'])

    def test_old_session_no_gnss_skips_ros_and_detects_source_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metadata.yaml';path.write_text('metadata')
            st=path.stat();record={**self.record,'bag':directory,'metadata_topics':[],
                                  'source_file_snapshot':{'metadata.yaml':{'size':st.st_size,'mtime_ns':st.st_mtime_ns}}}
            with mock.patch.object(anchor,'_read_samples',side_effect=AssertionError('ROS must not load')):
                result=anchor.extract_station_anchor(record,self.processing,self.config)
            self.assertEqual(result['reasons'],['no_gnss_topics'])
            path.write_text('changed metadata')
            with self.assertRaisesRegex(ValueError,'source changed'):
                anchor.extract_station_anchor(record,self.processing,self.config)

    def test_config_and_crop_reject_nonfinite(self):
        for cfg in ({'minimum_fixed_ratio':1.1},{'maximum_hdop':float('nan')},{'minimum_fixed_samples':True},
                    {'lever_arm_confirmed':True},{'datum':'unknown'}):
            with self.assertRaises(ValueError):anchor.validate_config(cfg)
        with self.assertRaises(ValueError):anchor.aggregate_station_samples(self.record,{},self.config,[])

    def test_approximate_lever_arm_provenance_preserved(self):
        cfg=anchor.validate_config({'lever_arm_lidar_m':[-2.,-.5,-.2],'lever_arm_confirmed':True,
                                    'lever_arm_source':'user_approximate_measurement','lever_arm_uncertainty_m':None})
        self.assertEqual(cfg['lever_arm_source'],'user_approximate_measurement')
        self.assertIsNone(cfg['lever_arm_uncertainty_m'])

    def test_cli_keeps_lever_arm_provenance_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bag=root/'bag';bag.mkdir();meta=bag/'metadata.yaml';meta.write_text('metadata')
            st=meta.stat();record={**self.record,'bag':str(bag),'metadata_topics':[],'processing':self.processing,
                                  'source_file_snapshot':{'metadata.yaml':{'size':st.st_size,'mtime_ns':st.st_mtime_ns}}}
            report=root/'import_report.json';report.write_text(json.dumps({'status':'complete','bags':[record]}))
            config=root/'config.json';config.write_text(json.dumps({**self.config,'lever_arm_lidar_m':[-2,-.5,-.2],
                'lever_arm_confirmed':True,'lever_arm_source':'user_approximate_measurement','lever_arm_uncertainty_m':None}))
            argv=['--import-report',str(report),'--config',str(config),'--output-dir',str(root/'out')]
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(anchor.main(argv),0)
            result=json.loads((root/'out/anchors.json').read_text())
            self.assertEqual(result['lever_arm_source'],'user_approximate_measurement')
            self.assertIsNone(result['lever_arm_uncertainty_m'])
            self.assertFalse(result['stations'][0]['eligible'])
            with self.assertRaises(FileExistsError):anchor.main(argv)


if __name__=='__main__':unittest.main()

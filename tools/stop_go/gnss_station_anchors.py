#!/usr/bin/env python3
"""Extract conservative antenna-position anchors from each final LiDAR time crop.

ROS imports are delayed. Invalid GNSS never removes a point-cloud station.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from .gnss_datum import validate_artifact_datum, lla_to_ecef, ecef_to_lla
except ImportError:
    from gnss_datum import validate_artifact_datum, lla_to_ecef, ecef_to_lla

DEFAULTS = {
    'datum': 'WGS84', 'datum_confirmed': False,
    'datum_reference_epoch': None, 'datum_source': None,
    'lever_arm_lidar_m': None, 'lever_arm_confirmed': False,
    'lever_arm_source': None, 'lever_arm_uncertainty_m': None,
    'topics': {'fix': '/gnss/fix', 'quality': '/gnss/quality', 'raw': '/gnss/nmea_raw'},
    'minimum_fixed_samples': 5, 'minimum_fixed_ratio': .8, 'minimum_span_s': 3.,
    'maximum_hdop': 2.5, 'maximum_differential_age_s': 3.,
    'maximum_horizontal_p95_m': .1, 'maximum_vertical_p95_m': .2,
}


def validate_config(config):
    result = {**DEFAULTS, **config}
    result['topics'] = {**DEFAULTS['topics'], **config.get('topics', {})}
    result.update(validate_artifact_datum(result))
    for key in ('datum_confirmed', 'lever_arm_confirmed'):
        if not isinstance(result[key], bool): raise ValueError(key+' must be boolean')
    if type(result['minimum_fixed_samples']) is not int or result['minimum_fixed_samples'] < 1:
        raise ValueError('minimum_fixed_samples must be a positive integer')
    for key in ('minimum_fixed_ratio', 'minimum_span_s', 'maximum_hdop',
                'maximum_differential_age_s', 'maximum_horizontal_p95_m', 'maximum_vertical_p95_m'):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(key+' must be finite and positive')
    if result['minimum_fixed_ratio'] > 1: raise ValueError('minimum_fixed_ratio must be <= 1')
    if set(result['topics']) != {'fix','quality','raw'} or len(set(result['topics'].values())) != 3:
        raise ValueError('three distinct GNSS topics are required')
    if any(not isinstance(s,str) or not s.startswith('/') for s in result['topics'].values()):
        raise ValueError('GNSS topic names must be absolute')
    lever = result['lever_arm_lidar_m']
    if lever is not None:
        a = np.asarray(lever, dtype=float)
        if a.shape != (3,) or not np.all(np.isfinite(a)): raise ValueError('lever arm must be three finite metres')
        result['lever_arm_lidar_m'] = a.tolist()
    if result['lever_arm_confirmed'] and lever is None: raise ValueError('confirmed lever arm is missing')
    if result['lever_arm_source'] is not None and not isinstance(result['lever_arm_source'],str):
        raise ValueError('lever_arm_source must be a string or null')
    uncertainty=result['lever_arm_uncertainty_m']
    if uncertainty is not None and (not _finite(uncertainty) or uncertainty<0):
        raise ValueError('lever_arm_uncertainty_m must be finite nonnegative or null')
    return result


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _interval(processing):
    a,b = processing.get('first_kept_time_ns'), processing.get('last_kept_time_ns')
    if type(a) is not int or type(b) is not int or a < 0 or b < a:
        raise ValueError('final imported receipt-time interval is missing or invalid')
    return a,b


def _base(record, processing, config):
    a,b = _interval(processing)
    return {'session':record['session'], 'station_id':record['station_id'],
            'physical_station_id':record.get('physical_station_id'), 'bag':record['bag'],
            'eligible':False, 'reasons':[], 'latitude_deg':None, 'longitude_deg':None,
            'datum':config['datum'], 'datum_confirmed':config['datum_confirmed'],
            'datum_reference_epoch':config['datum_reference_epoch'], 'datum_source':config['datum_source'],
            'ellipsoid_height_m':None, 'selected_interval_ns':[a,b],
            'time_basis':'final LiDAR bag receipt-time crop; exact GNSS host receipt stamps',
            'position_reference':'GNSS antenna; lever arm not applied by extraction',
            'config_sha256':_digest(config), 'processing_sha256':_digest(processing),
            'source_provenance':record.get('source_provenance', processing.get('source_provenance'))}


def _finite(value):
    return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)


def _parse_gga(raw):
    if not isinstance(raw,str) or not re.fullmatch(r'\$(?:GP|GN|GL)GGA,[^\r\n]*\*[0-9A-Fa-f]{2}',raw):
        raise ValueError('raw_gga_syntax')
    body,check = raw[1:].split('*')
    value=0
    for ch in body:value ^= ord(ch)
    if value != int(check,16):raise ValueError('raw_gga_checksum')
    f=body.split(',')
    if len(f)!=15 or not re.fullmatch(r'\d{6}(?:\.\d+)?',f[1]):raise ValueError('raw_gga_syntax')
    if int(f[1][:2])>23 or int(f[1][2:4])>59 or float(f[1][4:])>=61:raise ValueError('raw_gga_utc')
    if f[3] not in ('N','S') or f[5] not in ('E','W') or f[10]!='M' or f[12]!='M':
        raise ValueError('raw_gga_units_or_hemisphere')
    def degree(s,negative,maximum):
        v=float(s);d=math.floor(v/100);m=v-100*d
        if not math.isfinite(v) or v<0 or not 0<=m<60 or d>maximum or (d==maximum and m):
            raise ValueError('raw_gga_coordinate')
        return (-1 if negative else 1)*(d+m/60)
    lat=degree(f[2],f[3]=='S',90);lon=degree(f[4],f[5]=='W',180)
    result={'utc':f[1],'latitude':lat,'longitude':lon,'quality':int(f[6]),
            'satellites':int(f[7]),'hdop':float(f[8]),'altitude':float(f[9])+float(f[11]),
            'geoid_separation_m':float(f[11]),'differential_age_s':float(f[13]) if f[13] else None}
    if any(not _finite(result[k]) for k in ('hdop','altitude','geoid_separation_m')):
        raise ValueError('raw_gga_nonfinite')
    return result


def _ecef(coords, datum='WGS84'):
    return lla_to_ecef(coords, datum)


def _geodetic(xyz, datum='WGS84'):
    return ecef_to_lla(xyz, datum).tolist()


def _aggregate(coords, datum='WGS84'):
    xyz=_ecef(coords, datum);p,l=np.deg2rad(coords[0][:2]);sp,cp,sl,cl=np.sin(p),np.cos(p),np.sin(l),np.cos(l)
    rotation=np.array([[-sl,cl,0],[-sp*cl,-sp*sl,cp],[cp*cl,cp*sl,sp]])
    local=(xyz-xyz[0])@rotation.T;center=np.median(local,axis=0);residual=local-center
    geo=_geodetic(xyz[0]+center@rotation, datum)
    horizontal=np.linalg.norm(residual[:,:2],axis=1);vertical=np.abs(residual[:,2])
    return geo,{'horizontal_p95_m':float(np.quantile(horizontal,.95)),
                'vertical_p95_m':float(np.quantile(vertical,.95)),
                'horizontal_max_m':float(horizontal.max()),'vertical_max_m':float(vertical.max()),
                'enu_range_m':np.ptp(local,axis=0).tolist(),
                'method':f'coordinate-wise median in local ENU of {datum} ECEF positions'}


def aggregate_station_samples(record, processing, config, samples):
    """Pure validation/aggregation. samples are normalized typed bag messages."""
    config=validate_config(config);out=_base(record,processing,config);a,b=out['selected_interval_ns']
    groups=defaultdict(lambda:defaultdict(list));outside=0;malformed=0
    for sample in samples:
        kind=sample.get('kind');t=sample.get('stamp_ns');bag_t=sample.get('bag_receipt_ns')
        if kind not in ('fix','quality','raw') or type(t) is not int or type(bag_t) is not int:
            malformed+=1;continue
        if not(a<=t<=b and a<=bag_t<=b):outside+=1;continue
        if kind=='raw' and not re.match(r'^\$[A-Z]{2}GGA,',str(sample.get('sentence',''))):continue
        groups[t][kind].append(sample)
    excluded=Counter();accepted=[];selected_hashes=[]
    for t,g in sorted(groups.items()):
        for values in g.values():
            selected_hashes.extend(s['serialized_sha256'] for s in values if 'serialized_sha256' in s)
        if any(len(g.get(k,[]))!=1 for k in ('fix','quality','raw')):
            excluded['missing_or_duplicate_exact_stamp_match']+=1;continue
        fix=g['fix'][0];q=g['quality'][0].get('quality',{});raw=g['raw'][0].get('sentence')
        if not isinstance(q,dict):excluded['invalid_quality_json']+=1;continue
        required=('valid','rtk_fixed','checksum_valid','syntax_valid','driver_accepted')
        if q.get('receipt_ns')!=t or q.get('gga_quality')!=4 or any(q.get(k) is not True for k in required) or q.get('stale') is not False:
            excluded['not_valid_rtk_fixed']+=1;continue
        try:gga=_parse_gga(raw)
        except (ValueError,TypeError,OverflowError) as error:excluded[str(error) or 'invalid_gga']+=1;continue
        if gga['quality']!=4 or (q.get('raw_sentence') is not None and q['raw_sentence']!=raw):
            excluded['quality_raw_mismatch']+=1;continue
        coords=[fix.get(k) for k in ('latitude','longitude','altitude')]
        if any(not _finite(v) for v in coords) or abs(coords[0])>90 or abs(coords[1])>180:
            excluded['invalid_coordinates']+=1;continue
        longitude_delta=abs((coords[1]-gga['longitude']+180)%360-180)
        if abs(coords[0]-gga['latitude'])>1e-7 or longitude_delta>1e-7 or abs(coords[2]-gga['altitude'])>.001:
            excluded['fix_raw_coordinates_mismatch']+=1;continue
        hdop=q.get('hdop');age=q.get('differential_age_s')
        if not _finite(hdop) or not 0<=hdop<=config['maximum_hdop'] or abs(hdop-gga['hdop'])>1e-9:
            excluded['hdop_invalid_or_high']+=1;continue
        if not _finite(age) or not 0<=age<=config['maximum_differential_age_s'] or not _finite(gga['differential_age_s']) or abs(age-gga['differential_age_s'])>1e-9:
            excluded['differential_age_invalid_or_high']+=1;continue
        accepted.append({'stamp_ns':t,'coordinates':coords,'hdop':hdop,'age':age,'satellites':gga['satellites'],
                         'geoid_separation_m':gga['geoid_separation_m']})
    total=len(groups)+malformed;ratio=len(accepted)/total if total else 0.
    span=(accepted[-1]['stamp_ns']-accepted[0]['stamp_ns'])/1e9 if accepted else 0.
    out.update(counts={'receipt_epochs':total,'fixed_accepted':len(accepted),'fixed_ratio':ratio,
                       'outside_interval_messages':outside,'malformed_messages':malformed,
                       'excluded_epochs':dict(excluded)},span_s=span,
               selected_message_sha256=sorted(selected_hashes))
    if not total:out['reasons'].append('no_gnss_samples_in_selected_interval')
    if len(accepted)<config['minimum_fixed_samples']:out['reasons'].append('insufficient_fixed_samples')
    if ratio<config['minimum_fixed_ratio']:out['reasons'].append('insufficient_fixed_ratio')
    if span<config['minimum_span_s']:out['reasons'].append('insufficient_fixed_span')
    if not config['datum_confirmed']:out['reasons'].append('datum_not_confirmed')
    if accepted:
        geo,scatter=_aggregate([s['coordinates'] for s in accepted], config['datum'])
        out.update(latitude_deg=geo[0],longitude_deg=geo[1],ellipsoid_height_m=geo[2],scatter=scatter,
                   accepted_receipt_ns=[s['stamp_ns'] for s in accepted],
                   quality_bounds={'max_hdop':max(s['hdop'] for s in accepted),
                                   'max_differential_age_s':max(s['age'] for s in accepted),
                                   'min_satellites':min(s['satellites'] for s in accepted),
                                   'geoid_separation_m':sorted(set(s['geoid_separation_m'] for s in accepted))})
        if scatter['horizontal_p95_m']>config['maximum_horizontal_p95_m']:out['reasons'].append('horizontal_scatter_exceeded')
        if scatter['vertical_p95_m']>config['maximum_vertical_p95_m']:out['reasons'].append('vertical_scatter_exceeded')
    out['eligible']=not out['reasons']
    return out


def _verify_snapshot(record):
    root=Path(record['bag']).resolve()
    if not record.get('source_file_snapshot'):raise ValueError('import source snapshot missing')
    for name,expected in record['source_file_snapshot'].items():
        path=(root/name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):raise ValueError('source path escape')
        s=path.stat()
        if {'size':s.st_size,'mtime_ns':s.st_mtime_ns}!=expected:raise ValueError('source changed since LiDAR import: '+str(path))


def _read_samples(record, config):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    try:from .bag_reader_compat import reader_uri
    except ImportError:from bag_reader_compat import reader_uri
    topics=config['topics'];reverse={v:k for k,v in topics.items()}
    wanted={'fix':'sensor_msgs/msg/NavSatFix','quality':'std_msgs/msg/String','raw':'nmea_msgs/msg/Sentence'}
    classes={k:get_message(v) for k,v in wanted.items()}
    with reader_uri(record) as uri:
        reader=rosbag2_py.SequentialCompressionReader() if record.get('compression_format') else rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=uri,storage_id=record['storage_id']),rosbag2_py.ConverterOptions('cdr','cdr'))
        actual={x.name:x.type for x in reader.get_all_topics_and_types()}
        for k,topic in topics.items():
            if actual.get(topic)!=wanted[k]:raise ValueError('missing or incompatible GNSS topic: '+topic)
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics.values())))
        while reader.has_next():
            topic,data,t=reader.read_next();kind=reverse[topic];msg=deserialize_message(data,classes[kind])
            sample={'kind':kind,'bag_receipt_ns':int(t),'serialized_sha256':hashlib.sha256(data).hexdigest()}
            if kind=='quality':
                try:q=json.loads(msg.data)
                except ValueError:q={}
                if not isinstance(q,dict):q={}
                sample.update(stamp_ns=q.get('receipt_ns'),quality=q)
            else:
                sample['stamp_ns']=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)
                if kind=='fix':sample.update(latitude=msg.latitude,longitude=msg.longitude,altitude=msg.altitude,status=msg.status.status)
                else:sample['sentence']=msg.sentence
            yield sample
        del reader


def extract_station_anchor(record, processing, config):
    config=validate_config(config);out=_base(record,processing,config);_verify_snapshot(record)
    metadata=Path(record['bag'])/'metadata.yaml';metadata_sha=hashlib.sha256(metadata.read_bytes()).hexdigest()
    available={x['topic_metadata']['name'] for x in record.get('metadata_topics',[])}
    if not (available & set(config['topics'].values())):
        out.update(reasons=['no_gnss_topics'],counts={'receipt_epochs':0,'fixed_accepted':0,'fixed_ratio':0.})
    elif not set(config['topics'].values()).issubset(available):
        out.update(reasons=['incomplete_gnss_topics'],counts={'receipt_epochs':0,'fixed_accepted':0,'fixed_ratio':0.})
    else:
        out=aggregate_station_samples(record,processing,config,_read_samples(record,config))
    _verify_snapshot(record)
    if hashlib.sha256(metadata.read_bytes()).hexdigest()!=metadata_sha:raise ValueError('bag metadata changed during GNSS extraction')
    out['metadata_sha256']=metadata_sha;out['source_file_snapshot']=record['source_file_snapshot']
    out['integrity_scope']='import-bound storage SHA256 retained; metadata hash and all source size/mtime rechecked; selected GNSS serialized bytes hashed'
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-report',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    report_bytes=args.import_report.read_bytes();config_bytes=args.config.read_bytes()
    source=json.loads(report_bytes);config=validate_config(json.loads(config_bytes))
    if source.get('status')!='complete':raise ValueError('GNSS extraction requires a completed LiDAR import report')
    output=args.output_dir.resolve()
    if any(output==Path(r['bag']).resolve() or output.is_relative_to(Path(r['bag']).resolve()) for r in source['bags']):
        raise ValueError('output must be outside source bags')
    output.mkdir(parents=True,exist_ok=False)
    anchors=[];seen=set()
    for record in source['bags']:
        key=(record['session'],record['station_id'])
        if key in seen:raise ValueError('duplicate session/station identity')
        seen.add(key)
        anchor=extract_station_anchor(record,record['processing'],config);anchors.append(anchor)
        if len(anchors)%32==0:print(f'GNSS anchors: stations={len(anchors)}/{len(source["bags"])} eligible={sum(a["eligible"] for a in anchors)}',flush=True)
    if args.import_report.read_bytes()!=report_bytes or args.config.read_bytes()!=config_bytes:
        raise ValueError('import report or configuration changed during extraction')
    result={k:config[k] for k in ('datum','datum_confirmed','datum_reference_epoch','datum_source',
                                'ellipsoid','ellipsoid_parameters','datum_conversion_applied',
                                'lever_arm_lidar_m','lever_arm_confirmed',
                                'lever_arm_source','lever_arm_uncertainty_m')}
    result.update(schema_version=1,status='complete',config=config,stations=anchors,
                  import_report=str(args.import_report.resolve()),import_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
                  config_path=str(args.config.resolve()),config_sha256=hashlib.sha256(config_bytes).hexdigest())
    (output/'anchors.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(f'GNSS anchors complete: {sum(a["eligible"] for a in anchors)}/{len(anchors)} eligible; {output/"anchors.json"}',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())

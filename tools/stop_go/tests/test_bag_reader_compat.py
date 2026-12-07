"""CPU-only bag reader metadata compatibility and temporary-view regressions."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bag_reader_compat import reader_uri


class BagReaderCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='bag_metadata_test_')
        self.root=Path(self.temp.name)
        self.bag=self.root/'original_bag'
        self.bag.mkdir()
        self.profiles=[dict(history=1,depth=5,reliability=1,durability=2,
            deadline=dict(sec=2147483647,nsec=4294967295),
            lifespan=dict(sec=2147483647,nsec=4294967295),
            liveliness=1,liveliness_lease_duration=dict(sec=2147483647,nsec=4294967295),
            avoid_ros_namespace_conventions=False)]

    def tearDown(self):
        self.temp.cleanup()

    def make_bag(self,*,qos=None,compressed=False):
        files=['part_0.db3','segments/part_1.db3']
        if compressed:files=[name+'.zstd' for name in files]
        for number,name in enumerate(files):
            target=self.bag/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(f'fake storage shard {number}'.encode())
        (self.bag/'notes.txt').write_text('also copied when decompression can write')
        info=dict(version=9,storage_identifier='sqlite3',duration=dict(nanoseconds=12_000_000_000),
            starting_time=dict(nanoseconds_since_epoch=123456789),message_count=120,
            relative_file_paths=files,compression_format='zstd' if compressed else '',
            compression_mode='file' if compressed else '',ros_distro='jazzy',
            topics_with_message_count=[dict(topic_metadata=dict(name='/rslidar_points',
                type='sensor_msgs/msg/PointCloud2',serialization_format='cdr',
                offered_qos_profiles=copy.deepcopy(self.profiles if qos is None else qos),
                type_description_hash='RIHS01_unchanged'),message_count=120),
                dict(topic_metadata=dict(name='/old_string_topic',type='std_msgs/msg/String',
                    serialization_format='cdr',offered_qos_profiles='[]'),message_count=0)],
            files=[dict(path=name,starting_time=dict(nanoseconds_since_epoch=123456789),
                        duration=dict(nanoseconds=6_000_000_000),message_count=60) for name in files],
            custom_data=dict(owner='fixture',calibration='keep exactly'))
        metadata=dict(rosbag2_bagfile_information=info)
        (self.bag/'metadata.yaml').write_text(yaml.safe_dump(metadata,sort_keys=False))
        record=dict(bag=str(self.bag),storage_id='sqlite3',storage_files=list(files),
                    compression_format=info['compression_format'],compression_mode=info['compression_mode'])
        return record,metadata

    def snapshot(self):
        # atime can change from reading; all contents, directory entries and
        # mtime_ns must remain unchanged, including the source bag root itself.
        snapshot={}
        for path in [self.bag,*sorted(self.bag.rglob('*'))]:
            stat=path.lstat()
            snapshot[str(path.relative_to(self.bag))]=(path.is_dir(),path.is_symlink(),
                stat.st_mtime_ns,stat.st_size,path.read_bytes() if path.is_file() else None)
        return snapshot

    def test_legacy_qos_string_uses_original_uri(self):
        record,_=self.make_bag(qos=yaml.safe_dump(self.profiles))
        before=self.snapshot()
        with reader_uri(record,legacy_qos=True) as uri:
            self.assertEqual(Path(uri).resolve(),self.bag.resolve())
        self.assertEqual(self.snapshot(),before)

    def test_list_qos_preserves_content_version_other_fields_and_source(self):
        record,original=self.make_bag()
        before=self.snapshot()
        with reader_uri(record,legacy_qos=True) as uri:
            view=Path(uri)
            self.assertNotEqual(view.resolve(),self.bag.resolve())
            self.assertFalse((view/'metadata.yaml').is_symlink())
            converted=yaml.safe_load((view/'metadata.yaml').read_text())
            profiles=converted['rosbag2_bagfile_information']['topics_with_message_count'][0]['topic_metadata']['offered_qos_profiles']
            self.assertIsInstance(profiles,str)
            self.assertEqual(yaml.safe_load(profiles),self.profiles)
            restored=copy.deepcopy(converted)
            restored['rosbag2_bagfile_information']['topics_with_message_count'][0]['topic_metadata']['offered_qos_profiles']=self.profiles
            self.assertEqual(restored,original)
            for name in record['storage_files']:
                self.assertTrue((view/name).is_symlink())
                self.assertEqual((view/name).resolve(),(self.bag/name).resolve())
                self.assertEqual((view/name).read_bytes(),(self.bag/name).read_bytes())
            self.assertEqual(self.snapshot(),before)
        self.assertFalse(view.exists())
        self.assertEqual(self.snapshot(),before)

    def test_jazzy_leaves_list_qos_and_original_uri(self):
        record,_=self.make_bag()
        before=self.snapshot()
        with reader_uri(record,legacy_qos=False) as uri:
            self.assertEqual(Path(uri).resolve(),self.bag.resolve())
        self.assertEqual(self.snapshot(),before)

    def test_empty_qos_list_becomes_string_without_changing_meaning(self):
        record,_=self.make_bag(qos=[])
        with reader_uri(record,legacy_qos=True) as uri:
            metadata=yaml.safe_load((Path(uri)/'metadata.yaml').read_text())
            value=metadata['rosbag2_bagfile_information']['topics_with_message_count'][0]['topic_metadata']['offered_qos_profiles']
            self.assertIsInstance(value,str)
            self.assertEqual(yaml.safe_load(value),[])

    def test_exception_cleans_view_and_keeps_original_untouched(self):
        record,_=self.make_bag()
        before=self.snapshot();view=None
        with self.assertRaisesRegex(RuntimeError,'deliberate reader failure'):
            with reader_uri(record,legacy_qos=True) as uri:
                view=Path(uri)
                raise RuntimeError('deliberate reader failure')
        self.assertIsNotNone(view)
        self.assertFalse(view.exists())
        self.assertEqual(self.snapshot(),before)

    def test_file_compression_copies_all_files_and_isolates_reader_writes(self):
        for legacy in (False,True):
            with self.subTest(legacy_qos=legacy):
                record,_=self.make_bag(compressed=True)
                before=self.snapshot()
                with reader_uri(record,legacy_qos=legacy) as uri:
                    view=Path(uri)
                    self.assertNotEqual(view.resolve(),self.bag.resolve())
                    for name in ['metadata.yaml','notes.txt',*record['storage_files']]:
                        self.assertFalse((view/name).is_symlink())
                        self.assertNotEqual((view/name).stat().st_ino,(self.bag/name).stat().st_ino)
                    self.assertEqual((view/'notes.txt').read_text(),(self.bag/'notes.txt').read_text())
                    (view/record['storage_files'][0]).write_bytes(b'reader modifies its own copy')
                    (view/'segments/decompressed.db3').write_bytes(b'decompressed output')
                    (view/'metadata.yaml').write_text('reader may update metadata')
                    self.assertEqual(self.snapshot(),before)
                self.assertFalse(view.exists())
                self.assertEqual(self.snapshot(),before)

    def test_auto_detection_humble_string_api(self):
        record,_=self.make_bag()
        factory=mock.Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
        with mock.patch.dict(sys.modules,{'rosbag2_py':SimpleNamespace(TopicMetadata=factory)}):
            with reader_uri(record) as uri:
                self.assertNotEqual(Path(uri).resolve(),self.bag.resolve())
        self.assertTrue(factory.called)
        self.assertEqual(factory.call_args.kwargs['offered_qos_profiles'],'')

    def test_auto_detection_jazzy_rejects_string_api(self):
        record,_=self.make_bag()
        def factory(*args,**kwargs):
            if isinstance(kwargs.get('offered_qos_profiles'),str):
                raise TypeError('Jazzy requires a QoS sequence')
            return object()
        with mock.patch.dict(sys.modules,{'rosbag2_py':SimpleNamespace(TopicMetadata=factory)}):
            with reader_uri(record) as uri:
                self.assertEqual(Path(uri).resolve(),self.bag.resolve())

    def test_storage_path_escape_is_rejected(self):
        for name in ('../outside.db3',str(self.root/'outside.db3'),'escape.db3'):
            with self.subTest(name=name):
                record,metadata=self.make_bag()
                outside=self.root/'outside.db3';outside.write_bytes(b'outside must stay outside')
                if name=='escape.db3':(self.bag/name).symlink_to(outside)
                record['storage_files']=[name]
                info=metadata['rosbag2_bagfile_information'];info['relative_file_paths']=[name]
                (self.bag/'metadata.yaml').write_text(yaml.safe_dump(metadata))
                with self.assertRaises(ValueError):
                    with reader_uri(record,legacy_qos=True):pass
                if name=='escape.db3':(self.bag/name).unlink()

    def test_metadata_escape_cannot_hide_behind_safe_record_files(self):
        record,metadata=self.make_bag()
        (self.root/'outside.db3').write_bytes(b'outside')
        metadata['rosbag2_bagfile_information']['relative_file_paths']=['../outside.db3']
        (self.bag/'metadata.yaml').write_text(yaml.safe_dump(metadata))
        with self.assertRaises(ValueError):
            with reader_uri(record,legacy_qos=True):pass


if __name__=='__main__':unittest.main(verbosity=2)

"""Read newer ROS metadata with older readers without altering source bags."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile

import yaml


def _uses_string_qos():
    import rosbag2_py
    try:
        topic = rosbag2_py.TopicMetadata(name='/metadata_compatibility_probe',
            type='sensor_msgs/msg/PointCloud2', serialization_format='cdr', offered_qos_profiles='')
    except TypeError:
        return False
    return isinstance(topic.offered_qos_profiles, str)


@contextmanager
def reader_uri(record, legacy_qos=None):
    """Yield a ROS reader URI; provenance must continue to bind record['bag'].

    Only the QoS container representation is adapted, preserving all profile
    values and the original metadata version. Data files are symlinked for
    read-only storage, but file decompression uses independent copies.
    """
    source = Path(record['bag']).resolve()
    metadata = yaml.safe_load((source/'metadata.yaml').read_text())
    info = metadata['rosbag2_bagfile_information']
    files = info.get('relative_file_paths') or []
    if not files or ('storage_files' in record and list(record['storage_files']) != files):
        raise ValueError('reader metadata storage files differ from bound record')
    paths = []
    for name in files:
        relative = Path(name)
        path = (source/relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(source) or not path.is_file():
            raise ValueError('invalid or out-of-directory bag storage file')
        paths.append((relative,path))
    profiles = [item['topic_metadata'] for item in info.get('topics_with_message_count', [])]
    needs_conversion = any(isinstance(item.get('offered_qos_profiles'),list) for item in profiles)
    if needs_conversion:
        needs_conversion = _uses_string_qos() if legacy_qos is None else bool(legacy_qos)
    decompress = bool(record.get('compression_format')) and record.get('compression_mode','').lower() == 'file'
    if not needs_conversion and not decompress:
        yield str(source)
        return
    with tempfile.TemporaryDirectory(prefix='hdmap_rosbag_reader_') as directory:
        target = Path(directory)/'bag'
        if decompress:
            shutil.copytree(source,target)
        else:
            target.mkdir()
            for relative,path in paths:
                link=target/relative
                link.parent.mkdir(parents=True,exist_ok=True)
                link.symlink_to(path)
        if needs_conversion:
            for item in profiles:
                qos=item.get('offered_qos_profiles')
                if isinstance(qos,list):
                    item['offered_qos_profiles']=yaml.safe_dump(qos,sort_keys=False)
            (target/'metadata.yaml').write_text(yaml.safe_dump(metadata,sort_keys=False))
        yield str(target)

import os
from glob import glob

from setuptools import setup

package_name = 'wheeltec_yolo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.json')),
        (os.path.join('share', package_name, 'sounds'), glob('sounds/*.wav')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='wheeltec',
    maintainer_email='wheeltec@wheeltec.net',
    description='R550 月面巡视小车：YOLO 检测 + 决策状态机 + 云台桥接',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detect_node = wheeltec_yolo.detect_node:main',
            'mock_detector = wheeltec_yolo.mock_detector:main',
            'decide_node = wheeltec_yolo.decide_node:main',
            'gimbal_bridge = wheeltec_yolo.gimbal_bridge:main',
            'bgm_player = wheeltec_yolo.bgm_player:main',
            'range_calib = wheeltec_yolo.range_calib:main',
            'stuck_watchdog = wheeltec_yolo.stuck_watchdog:main',
            'patrol_planner = wheeltec_yolo.patrol_planner:main',
            'environment_monitor = wheeltec_yolo.environment_monitor:main',
            'dynamic_object_monitor = wheeltec_yolo.dynamic_object_monitor:main',
            'patrol_sound = wheeltec_yolo.patrol_sound:main',
        ],
    },
)

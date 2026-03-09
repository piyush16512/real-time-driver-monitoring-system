import os
import urllib.request

FILES = {
    'face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    'hand_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
}

HERE = os.path.dirname(__file__)


def reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = downloaded / total_size * 100
        print(f'\r{pct:5.1f}% downloaded', end='')
    else:
        print(f'\r{downloaded} bytes', end='')


def download_all():
    for name, url in FILES.items():
        dst = os.path.join(HERE, name)
        if os.path.exists(dst):
            print(f'{name} already present')
            continue
        print(f'Downloading {name}...')
        urllib.request.urlretrieve(url, dst, reporthook)
        print('\nSaved to', dst)


if __name__ == '__main__':
    download_all()

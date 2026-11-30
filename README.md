# Assignment 03 - 3D Motion Data Post-Processing

원더걸스 Tell Me 커버 영상(YouTube Shorts)에서 MediaPipe BlazePose로 3D 관절 좌표(33개)를 뽑고 후처리한 과제입니다.
제공된 높이 보정에 spike 제거와 Butterworth 필터(6Hz)를 추가했고, 결과를 Unity 캐릭터로 재생해서 확인했습니다.

발표 자료는 `docs/` 폴더에 있습니다.

## 폴더

- `AI_ML_Python_Final/final_project` : 파이썬 코드, 데이터, 결과 그래프
- `AI_ML_Unity_Final/UnityProject` : Unity 프로젝트 (시각화)
- `docs` : 발표 PPT

## Python 실행

conda 환경을 만들고 `final_project` 폴더에서 실행하면 됩니다.

```
cd AI_ML_Python_Final/final_project
conda env create -f environment.yml
conda activate ai_ml_final
```

```
python scripts/p1_2_post_processing.py
python scripts/p1_3_compare.py
```

- `p1_2_post_processing.py` : 후처리 후 `data/processed`에 npy, csv 파일을 저장합니다. 끝나면 viser로 높이 보정만 한 것(왼쪽)과 후처리한 것(오른쪽)을 같이 재생합니다. 브라우저에서 http://localhost:8080 으로 접속하면 되고, 뷰어 없이 실행하려면 `--no-vis`를 붙이면 됩니다.
- `p1_3_compare.py` : 지터, cutoff별 비교 결과를 출력하고 `results` 폴더에 그래프를 저장합니다.

추출한 키포인트(`data/raw_keypoints/tellme.npz`)는 올려두었기 때문에 영상 없이 바로 실행됩니다.
영상은 저작권 때문에 올리지 않았고, 키포인트를 다시 뽑고 싶으면 `python scripts/p1_create_raw_keypoints.py`를 실행하면 영상(https://www.youtube.com/shorts/5Lyph0xCNiY)을 받아서 다시 추출합니다.

## Unity 실행

Unity 2022.3.62f3 버전으로 `AI_ML_Unity_Final/UnityProject`를 열었습니다. (처음 열 때 임포트 시간이 좀 걸립니다.)

1. `Assets/Scenes/BlazePose.unity` 씬을 엽니다.
2. Play를 누르고 Hierarchy에서 `World`를 선택합니다.
3. Inspector에서 `CSV Loader: Load CSV File Directory`를 누르고 `AI_ML_Python_Final/final_project/data/processed` 폴더를 선택합니다.
4. `Select CSV Data`에 번호를 넣습니다. `0`은 `tellme_smooth.csv`(후처리), `1`은 `tellme_target.csv`(높이 보정만)이고, 옆에 선택된 파일 이름이 나옵니다.
5. `reset & play animation`을 누르면 캐릭터가 동작을 재생합니다.

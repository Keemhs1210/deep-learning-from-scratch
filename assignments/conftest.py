"""pytest 공통 설정.

`assignments/` 하위 어디서 pytest를 돌리든, 공용 유틸(`common/`)을 import 할 수 있도록
sys.path에 추가한다. 덕분에 각 stage 테스트에서 `from gradient_check import ...`가 동작한다.

pytest는 테스트 파일에서 위로 올라가며 conftest.py를 자동 수집하므로,
`pytest assignments/stage2_linear_classifier` 같은 호출에서도 이 파일이 로드된다.
"""
import os
import sys

_COMMON = os.path.join(os.path.dirname(__file__), "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

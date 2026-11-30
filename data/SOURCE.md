# 데이터 출처와 변수

Gerritsma, J., Onnink, R., & Versluis, A. (1981). Yacht Hydrodynamics. UCI Machine Learning Repository. https://doi.org/10.24432/C5XG7R

공식 설명 — https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics

공식 ZIP — https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip

CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/

원본 `yacht_hydrodynamics.data`의 행과 숫자를 바꾸지 않고 포함했다. 22개 선체 형상에 속도 조건 14개씩 적용한 308개 기록이다.

| 열 이름 | 원문 의미 |
|---|---|
| lcb | Longitudinal position of center of buoyancy |
| cp | Prismatic coefficient |
| length_displacement | Length-displacement ratio |
| beam_draught | Beam-draught ratio |
| length_beam | Length-beam ratio |
| froude | Froude number |
| resistance | Residuary resistance per unit weight of displacement |

수치와 무차원 저항 지표는 원자료 척도로 학습·표시한다. 이를 뉴턴 단위의 총저항이나 연료 소비량으로 바꾸지 않았다. 출력 비교는 실험 범위 안에서 진행한다. 각 열 범위에 맞는 새로운 계수 조합도 실제 선체로 성립하는지 별도 검증이 필요하다.

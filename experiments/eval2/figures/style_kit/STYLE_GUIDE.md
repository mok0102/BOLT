# Figure 양식 가이드: compute 비교 그림 양식

이 폴더의 파일만으로 같은 모양의 그림을 만들 수 있습니다.

- `STYLE_GUIDE.md` (이 문서)
- `matched_compute_mol.png`, `matched_compute_peptide.png` (기준 그림)

코드는 `matplotlib`, `numpy`, `pandas`만 씁니다. 저장소가 없어도 됩니다.

## 1. 기준 그림

mol:

![기준 그림 (mol)](matched_compute_mol.png)

peptide:

![기준 그림 (peptide)](matched_compute_peptide.png)

두 그림 모두 BOLT와 ORPT를 **누적 training oracle call**(학습에 쓴 oracle 호출 수)에 맞춰 비교합니다. 왼쪽 패널은 초기 pool, 오른쪽 패널은 BO를 마친 뒤의 점수입니다. 점 옆의 숫자는 milestone(학습한 task 수)입니다.

## 2. 구성 요소

| # | 요소 | 모양 |
|---|---|---|
| 1 | 패널 | 가로 2개. 왼쪽 "Initial pool", 오른쪽 "After BO". x는 같은 비용 축, y(점수) 범위는 패널마다 따로 |
| 2 | x축 | 누적 비용, log 스케일. 눈금은 1·2·5 × 10^n, `5M` 형식. 보조 눈금에는 글자 없음 |
| 3 | y축 | 라벨에 방향을 적음. mol은 선형, peptide(MIC)는 log에 일반 숫자 눈금 |
| 4 | 선 | BOLT는 점선, ORPT는 실선. 굵기 1.8 |
| 5 | 마커 | 각 데이터 점에 채운 원, 크기 4.5 |
| 6 | 숫자 라벨 | 점 옆 milestone 숫자. 선과 같은 색, 6.5 pt, **흰 테두리**. 상대 선과 반대쪽에 둠 |
| 7 | 음영 띠 | 두 방법의 비용 범위가 겹치는 구간. 연한 회색 |
| 8 | 빈 원 | BOLT의 비용 범위를 넘어선 ORPT 점 |
| 9 | legend | 오른쪽 패널 **바깥 오른쪽**에 한 번만. 음영과 빈 원 설명도 포함. 테두리 없음 |
| 10 | 여백 | 데이터 주변 x 6%, y 15% |

숫자 라벨 위치: 점이 상대 곡선보다 아래에 있으면 점 아래에, 위에 있으면 점 위에 놓습니다. 상대 곡선의 비용 범위를 벗어난 점은 BOLT는 위, ORPT는 아래에 놓습니다. 그래서 숫자가 다른 선 위에 얹히지 않습니다.

## 3. 바로 쓰는 코드

아래 함수가 기준 그림 2장을 그대로(픽셀까지 같게) 다시 만듭니다. 폰트, 색, 크기가 모두 코드 안에 있습니다.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

GRID, MUTED, INK = "#e1e0d9", "#898781", "#1a1a1a"
FIGSIZE, DPI, LW, MS = (4.4, 2.75), 300, 1.8, 4.5
COLOR = {"BOLT": "#3C5488", "ORPT": "#DC0000"}   # one fixed color per method family


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True,
        "figure.figsize": FIGSIZE, "figure.dpi": DPI, "savefig.dpi": DPI,
        "savefig.bbox": "tight", "legend.frameon": False,
    })


def cost_curve(table, ylabel, out, log_y=False, extra=None):
    """table: columns arm ('BOLT' or 'ORPT'), milestone, train_oracle_calls, init_mean, final_mean.
    extra (optional): one row per single-point arm, columns label, family ('BOLT'/'ORPT'), marker,
    train_oracle_calls, init_mean, final_mean. Drawn as hollow markers in the family color."""
    table = table.replace({"arm": {"ORPT-H1": "ORPT", "ORPT-MI": "ORPT"}})
    set_style()
    w, h = FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * w, h))
    bolt_max = table[table.arm == "BOLT"].train_oracle_calls.max()
    orpt_min = table[table.arm == "ORPT"].train_oracle_calls.min()
    for ax, (col, title) in zip(axes, (("init", "Initial pool"), ("final", "After BO"))):
        ax.axvspan(max(orpt_min, table.train_oracle_calls.min()), bolt_max, color=GRID, alpha=0.5,
                   lw=0, label="cost range covered by both arms")
        for arm in ("BOLT", "ORPT"):
            sub = table[table.arm == arm].sort_values("train_oracle_calls")
            color = COLOR[arm]
            ax.plot(sub.train_oracle_calls, sub[f"{col}_mean"], color=color, lw=LW,
                    ls="--" if arm == "BOLT" else "-", marker="o", ms=MS, label=arm)
            # Number label on the side facing away from the other arm's curve, with a white halo.
            other = table[table.arm != arm].sort_values("train_oracle_calls")
            ox, oy = np.log10(other.train_oracle_calls.to_numpy()), other[f"{col}_mean"].to_numpy()
            for r in sub.itertuples():
                y, lx = getattr(r, f"{col}_mean"), np.log10(r.train_oracle_calls)
                below = y < np.interp(lx, ox, oy) if ox[0] <= lx <= ox[-1] else arm != "BOLT"
                txt = ax.annotate(str(r.milestone), (r.train_oracle_calls, y), textcoords="offset points",
                                  xytext=(0, -11 if below else 6), ha="center", fontsize=6.5, color=color,
                                  zorder=6)
                txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
            if arm == "ORPT":   # points beyond BOLT's cost range: hollow
                beyond = sub[sub.train_oracle_calls > bolt_max]
                ax.plot(beyond.train_oracle_calls, beyond[f"{col}_mean"], ls="none", marker="o", ms=MS,
                        mfc="white", mec=color)
        if extra is not None:
            for r in extra.itertuples():
                ax.plot(r.train_oracle_calls, getattr(r, f"{col}_mean"), ls="none", marker=r.marker,
                        ms=MS + 1.5, mfc="white", mec=COLOR[r.family], mew=1.6, zorder=5, label=r.label)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if log_y:   # use for a strictly positive, lower-is-better score such as MIC
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.margins(x=0.06, y=0.15)
        ax.set_xlabel("Cumulative training oracle calls")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linewidth=0.6, color=GRID)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", mfc="white", mec="#555555", ms=MS))
    labels.append("beyond BOLT's cost range" if extra is None else "ORPT beyond BOLT's cost range")
    axes[1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                   borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
```

### 사용 예 (mol 기준 그림의 데이터)

위 코드를 먼저 실행한 뒤 아래를 실행합니다. 데이터는 소수점 넷째 자리까지 반올림한 값이라 기준 그림과 눈에 띄는 차이는 없습니다.

```python
import io

DATA = """arm,milestone,train_oracle_calls,init_mean,final_mean
BOLT,126,756000,6.4101,6.6165
BOLT,252,1512000,6.4334,6.6117
BOLT,378,2268000,6.4816,6.6244
BOLT,630,3780000,6.4867,6.6232
BOLT,900,5400000,6.5176,6.6319
ORPT-H1,126,2217600,6.4136,6.6113
ORPT-H1,252,5896800,6.5026,6.6292
ORPT-H1,378,11037600,6.4674,6.6054
ORPT-H1,630,25704000,6.5395,6.6468
ORPT-H1,900,46533600,6.5851,6.6738
"""
table = pd.read_csv(io.StringIO(DATA))
cost_curve(table, "Best affinity score (higher is better)", "my_figure_mol.png")
# peptide는 y축을 log로: cost_curve(table, "Best MIC (lower is better)", "my_figure_peptide.png", log_y=True)
```

### 입력 데이터 형식

`table`은 한 줄이 한 점(방법 x milestone)입니다.

| 열 | 뜻 |
|---|---|
| arm | `BOLT` 또는 `ORPT` (`ORPT-H1`, `ORPT-MI`는 자동으로 `ORPT`가 됨) |
| milestone | 학습한 task 수 (점 옆 숫자) |
| train_oracle_calls | 그 checkpoint를 만드는 데 쓴 누적 oracle 호출 수 (x 위치) |
| init_mean | 왼쪽 패널 값: 초기 pool 끝에서의 best score, held-out 50 task 평균 |
| final_mean | 오른쪽 패널 값: BO를 마친 뒤의 best score, 같은 50 task 평균 |

## 4. 새 실험 결과를 넣는 법

한 시점(milestone 900)만 있는 arm은 곡선이 아니라 **점 하나**로 같은 그림에 얹습니다. `cost_curve`의 `extra` 인자를 씁니다.

- 같은 방법의 변형은 **같은 색에 마커 모양만** 바꿉니다. 빈 마커로 그려 곡선의 채운 원과 구분합니다.
- x 위치는 그 arm을 만드는 데 쓴 누적 training oracle call입니다.
- legend에는 변형 이름을 그대로 적습니다.

새로 만드는 두 arm:

| arm | 뜻 | 색 / 마커 | x (peptide) | x (mol) |
|---|---|---|---|---|
| BOLT-matched | BOLT의 task당 BO oracle 예산을 ORPT-900의 평균(peptide 66,704, mol 51,704 call)으로 늘려 만든 BOLT | BOLT 남색, 네모 | 60,033,600 | 46,533,600 |
| SFT (ORPT chain, pre-DPO) | ORPT 학습 chain 안에서 DPO 직전의 SFT 모델. 논문의 BOLT와는 다른 모델 | ORPT 빨강, 마름모 | 49,593,600 | 36,093,600 |

ORPT-900은 이미 곡선의 마지막 점입니다(x는 BOLT-matched와 같음).

```python
extra = pd.DataFrame([
    dict(label="BOLT (ORPT-matched budget)", family="BOLT", marker="s",
         train_oracle_calls=46_533_600, init_mean=float("nan"), final_mean=float("nan")),  # 실제 값으로 교체
    dict(label="SFT (ORPT chain, pre-DPO)", family="ORPT", marker="D",
         train_oracle_calls=36_093_600, init_mean=float("nan"), final_mean=float("nan")),  # 실제 값으로 교체
])
cost_curve(table, "Best affinity score (higher is better)", "my_figure_mol_new.png", extra=extra)
```

**이 두 arm의 점수는 아직 없습니다.** 학습과 평가가 진행 중이고, 끝나면 `init_mean`, `final_mean` 값을 전달합니다. 위 예의 `nan`은 자리표시자입니다. 값을 넣기 전에는 점은 그려지지 않고 legend 항목만 나옵니다.

## 5. 다른 figure를 이 양식으로 바꿀 때 (권장)

아래는 기준 그림의 규칙이 아니라, 기존 figure들의 방식에 맞춘 권장입니다. 바꿀 figure에 따라 조정하세요.

다음은 **그대로 가져옵니다**: 1·3·4·5·9·10번, 색, 폰트, 라벨 문구의 형식("... (higher is better)").

| 원래 figure | 바꿀 때 |
|---|---|
| 점이 몇 개뿐인 비교(milestone, task 수, k 등) | 이 양식 그대로. 점마다 숫자 라벨(6번)을 붙이고, 두 방법의 범위가 겹치면 음영(7번)을 씁니다. |
| 점이 수천 개인 곡선(BO trajectory) | 마커(5번)와 숫자 라벨(6번)은 뺍니다. 선만 그립니다. 나머지는 같습니다. |
| x가 비용이 아닌 경우 | x가 한 자릿수 이상 넓게 퍼질 때만 log로 합니다. 아니면 선형입니다. |
| 시리즈가 6개를 넘는 경우 | 숫자 라벨 대신 legend로만 구분합니다. 색은 방법별 고정 색을 씁니다. |
| 한 시점의 arm 비교 | 4절처럼 곡선에 점으로 얹거나, 점 + 95% 신뢰구간으로 그립니다. |

패널을 둘로 나눌 때는 "Initial pool"(초기 pool 끝)과 "After BO"(최종 budget)를 씁니다.

## 6. 스타일 값

`set_style()`에 모두 들어 있습니다. 요약은 다음과 같습니다.

| 항목 | 값 |
|---|---|
| 폰트 | serif (DejaVu Serif, 없으면 Times). 기본 9 pt, 눈금 8 pt, legend 8 pt |
| 글자색 / 축 색 | `#1a1a1a` / `#898781` |
| 축 | 위·오른쪽 spine 제거. grid `#e1e0d9`, 굵기 0.6, 데이터 아래 |
| 패널 1개 | 4.4 x 2.75 inch, 300 dpi, `bbox_inches="tight"` |
| 선 / 마커 | 1.8 / 4.5 |

방법별 색 (제안 방법 ORPT의 빨강은 baseline이 쓰지 않습니다):

| 방법 | 색 | 방법 | 색 |
|---|---|---|---|
| ORPT | `#DC0000` | MTBO | `#999933` |
| ORPT-H0 (ablation) | `#F39B7F` | POGPE | `#AA4499` |
| BOLT | `#3C5488` | SGPE | `#117733` |
| STBO | `#44AA99` | OptFormer | `#882255` |
| | | LLAMBO | `#6F6F6F` |

- 그림에는 논문 용어를 씁니다. `ORPT-MI`와 `ORPT-H1`은 "ORPT"로, `ORPT-H0`만 그대로 표시합니다.
- 순서가 있는 양(milestone 126 → 900)을 색으로 보일 때는 viridis를 쓰고, BOLT/ORPT 구분은 선 모양(점선/실선)으로 합니다. 이 경우만 "색 = 방법" 규칙의 예외입니다.

## 7. 체크리스트

- [ ] 방법 이름이 같으면 다른 그림과 같은 색이다.
- [ ] legend는 오른쪽 바깥에 한 번만 있고 테두리가 없다.
- [ ] y축은 한 개다. 단위가 다른 값은 그림을 나눴다.
- [ ] y 라벨에 방향("higher/lower is better")을 적었다.
- [ ] 숫자 라벨이 다른 선 위에 얹히지 않는다. 흰 테두리를 넣었다.
- [ ] 그림에 쓴 숫자를 PNG와 같은 이름의 CSV로 같이 저장했다.

## 8. 캡션에 적을 약속

- 점수는 held-out 50 task의 평균입니다. 초기 pool 끝(k = 0)과 최종 budget 시점의 feasible-only running best를 씁니다. 최종 시점은 peptide 19,000 true oracle call, mol 5,000 call입니다.
- 방법들이 같은 task를 푸므로 차이는 **task 단위 paired**로 검정합니다. 막대가 겹치는지로 판단하지 않습니다.
- 차이(advantage)는 첫 번째로 적은 arm이 좋으면 양수입니다. 95% 신뢰구간은 task에 대한 paired percentile bootstrap(10,000회, seed 0)입니다.

## 9. 저장소가 있을 때

같은 그림을 만드는 원래 코드입니다. 위 `cost_curve`는 이 코드를 저장소 없이 쓰도록 옮긴 것입니다.

- 기준 그림: `experiments/eval2/compute/matched_compute.py`의 `plot()`
- 새 arm 점 + dot/CI 그림: `experiments/eval2/compute/arm_compare.py`
- 스타일 값: `experiments/eval2/figures/style.py`
